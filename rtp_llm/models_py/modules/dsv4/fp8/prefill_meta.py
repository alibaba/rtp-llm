"""DSV4 FP8 prefill metadata builders, ragged planners, and broadcast helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8 import _kv_cache_utils as _kvu
from rtp_llm.models_py.modules.dsv4.fp8 import _pool_reader as _pr
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as _cmp
from rtp_llm.models_py.modules.dsv4.fp8._prefill_slot_mapping import (  # noqa: F401
    BIND_KEEP,
    CsaPrefillMeta,
    HcaPrefillMeta,
    PrefillMeta,
    PrefillQKV,
    SwaPrefillMeta,
    WorkspaceMeta,
    _build_pool_spec,
    _build_suffix_pool_slot_mapping,
    _cp_vec,
    _excl_cumsum_i32,
    _flat_1d,
    _flat_opt,
    _flatten_varlen,
    _pool_fill_args,
    _RaggedPlan,
    _same_storage_view,
    _to_dt,
    bind_attn_cache,
    is_cuda_stream_capturing,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rtp_llm.models_py.modules.dsv4.cp import CPContext
    from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
    from rtp_llm.models_py.modules.dsv4.transformer import V4Transformer

_VARLEN_META_KEYS = (
    "use_varlen batch_size cu_seqlens input_lengths prefix_lengths "
    "position_ids req_id_per_token max_seqlen_q"
).split()
_HOST_KEYS = ("host_input_lengths", "host_input_lengths_global", "host_prefix_lengths")
_BUILD_OPT_KEYS = ("sp_per_req", *_VARLEN_META_KEYS[2:7])
_CMP_PREP_KEYS = (
    "use_varlen has_prefix sp_int seqlen position_ids req_id_per_token cu_seqlens"
).split()


def _swa_ops():
    from rtp_llm.models_py.modules.dsv4.fp8 import _swa_ops_triton

    return _swa_ops_triton


def _swa_dq():
    from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton

    return _swa_dequant_triton


def _int_tuple(vals) -> Optional[Tuple[int, ...]]:
    return None if vals is None else tuple(int(v) for v in vals)


def _cpu_tuple(t: Optional[torch.Tensor], n: Optional[int] = None):
    if t is None or t.device.type != "cpu" or (n is not None and t.numel() < n):
        return None
    return _int_tuple((t[:n] if n is not None else t).tolist())


def _ctx_hosts(ctx):
    if ctx is None:
        return None, None, None
    c_hi = _int_tuple(ctx.chunk_lengths_per_req)
    c_hg = ctx.input_lengths_global_host
    return c_hi, c_hg, _int_tuple(ctx.prefix_lengths_host)


def _has_cp_global(ctx) -> bool:
    if ctx is None:
        return False
    return None not in (ctx.cu_seqlens_global, ctx.input_lengths_global)


def _resolve_host_lengths(cp_ctx, cp_on, cu, inp, pf, host_t):
    hi, hg, hp = host_t
    if cp_on:
        c_hi, c_hg, c_hp = _ctx_hosts(cp_ctx)
        r_hi = c_hi if hi is None else hi
        return r_hi, (c_hg if hg is None else hg), (c_hp if hp is None else hp)
    if hi is None and cu.device.type == "cpu":
        hi = _int_tuple((cu[1:] - cu[:-1]).tolist())
    hi = _cpu_tuple(inp) if hi is None else hi
    return hi, (hi if hg is None else hg), (_cpu_tuple(pf) if hp is None else hp)


def _eff_host_lens(ctx, cp_w, hi, hp, inp, pf, n):
    _, c_in, c_pf = _ctx_hosts(ctx)
    ei = (hi or c_in) if cp_w else (hi or _cpu_tuple(inp, n))
    ep = (c_pf if cp_w else hp) or c_pf or _cpu_tuple(pf, n)
    return ei, ep


def _resolve_any_cont(any_cont, reuse, h_pf, B, pf) -> bool:
    if any_cont is not None:
        return bool(any_cont)
    if reuse is not None:
        return bool(reuse.any_cont)
    if h_pf is not None and len(h_pf) == B:
        return any(int(p) > 0 for p in h_pf)
    if pf.is_cuda and is_cuda_stream_capturing():
        raise RuntimeError("CUDA Graph prefill metadata requires host-derived any_cont")
    return bool((pf > 0).any().item())


def _plan_ragged_host(dev, B, win, r, need_off, hi, hp) -> _RaggedPlan:
    ch = [(int(p) + int(l)) // r for p, l in zip(hp, hi)] if r > 0 else [0] * B
    gh = [int(l) + min(int(p), win - 1) for p, l in zip(hp, hi)]
    pl = _RaggedPlan(N=max(ch, default=0), gather_len_max=max(gh, default=0))
    if not need_off:
        return pl
    cuc, cus, acc, bd = [], [], 0, _swa_dq().build_dequant_cu_tiles_from_host
    for nb, gb in zip(ch, gh):
        cuc.append(acc)
        cus.append(acc + nb)
        acc += nb + gb
    pl.total_ws_rows, pl.cu_swa_cpu = acc, tuple(cus)
    if r > 0:
        c2d = torch.tensor([cuc, cus], dtype=torch.int32, device=dev)
        pl.cu_cmp, pl.cu_swa, pl.total_cmp_tokens = c2d[0], c2d[1], sum(ch)
        pl.cmp_cu_tiles, pl.cmp_total_tiles = bd(ch, device=dev)
    else:
        pl.cu_swa = torch.tensor(cus, dtype=torch.int32, device=dev)
    swah = [min(int(p), win - 1) for p in hp]
    pl.swa_cu_tiles, pl.swa_total_tiles = bd(swah, device=dev)
    return pl


def _plan_ragged_device(dev, r, need_off, gr, Pr, Nr) -> _RaggedPlan:
    if not need_off:
        return _RaggedPlan(gather_len_max=int(gr.max().item()))
    dq = _swa_dq()
    tt, gi = dq.TILE_T, _to_dt(gr, dev, torch.int32)
    st, sct = (Pr + tt - 1) // tt, dq.build_dequant_cu_tiles_device(Pr)
    wr = _to_dt(Nr + gr, dev, torch.int32) if r > 0 else gi
    vec = [gi.max(), wr.sum(), st.sum()]
    if r > 0:
        vec += [Nr.max(), Nr.sum(), ((Nr + tt - 1) // tt).sum()]
    v = [int(x) for x in torch.stack(vec).tolist()]
    cu_w = _excl_cumsum_i32(wr, dev)
    if r <= 0:
        a, b = (0, v[0], None, v[1], None, cu_w), (None, None, None, sct, v[2])
        return _RaggedPlan(*a, *b)
    cu_s = (cu_w + _to_dt(Nr, dev, torch.int32)).contiguous()
    a = (v[3], v[0], v[4], v[1], cu_w, cu_s, None)
    b = (dq.build_dequant_cu_tiles_device(Nr), v[5], sct, v[2])
    return _RaggedPlan(*a, *b)


def _plan_ragged(frame, dev, win, r, cap, need_off, hi, hp, sle, gr, Pr, tail=None):
    _, B, cue, _, _ = frame
    Nr, btb, ctpb = tail if tail is not None else (None, 0, 0)
    if cap:
        nm, pc = (btb * ctpb // r if r > 0 else 0), (win - 1 if need_off else 0)
        pl = _RaggedPlan(N=nm, gather_len_max=sle + pc)
        if need_off:
            ar = torch.arange(B, dtype=torch.int32, device=dev)
            pl.cu_cmp = (ar * (nm + pc) + cue[:-1]).contiguous()
            pl.cu_swa = (pl.cu_cmp + nm).contiguous() if r > 0 else pl.cu_cmp
            pl.total_ws_rows = B * (nm + pc) + sle
        return pl
    if hi is not None and len(hi) == B and hp is not None and len(hp) == B:
        return _plan_ragged_host(dev, B, win, r, need_off, hi, hp)
    return _plan_ragged_device(dev, r, need_off, gr, Pr, Nr)


def _swa_pool_ready(attn):
    bt_map = attn._block_tables_by_type
    bt = bt_map[_kv.SWA_KV] if (bt_map is not None and _kv.SWA_KV in bt_map) else None
    eb = attn._swa_entries_per_block()
    if attn._kv_cache is None or bt is None or bt.numel() == 0 or eb <= 0:
        return None, 0
    return bt, eb


def _resolve_swa_cache_read_slots(
    attn, bt, cs, cg, eb, tpb, cap, win, hp, wB, rm=None, rc=None
):
    bs = attn._swa_cp_byte_sliced()
    ok = rm is not None and (rm.shape[0], rm.device) == (wB, bt.device)
    if ok and (not bs or rc is not None):
        return rm, rc
    has_hp = hp is not None and len(hp) == wB
    hmg = min(max((int(p) for p in hp), default=0), win - 1) if has_hp else None
    mg = (win - 1) if cap else hmg
    k1 = dict(block_table=bt, seq_lens=cs, gather_lens=cg, entries_per_block=eb)
    k2 = dict(tokens_per_block_for_block_table=tpb, ring_entries=eb, max_gather=mg)
    mp = _build_suffix_pool_slot_mapping(**k1, **k2)
    tag = "swa.gather_cp_byte.slot_indices"
    return mp, attn._build_swa_cp_byte_compaction(
        mp, eb, tag, "skip_any", gather_lens=cg
    )


def _compute_swa_slot_in_flat(frame, pos, req, pf, M, win, base, cus, dev):
    cp_on, wB, cue, _, slf = frame
    ops, pfd = _swa_ops(), _to_dt(pf, dev, pf.dtype)
    kw = {"M": M, "window_size": win, "base_offset": base, "cu_swa_offsets": cus}
    if cp_on:
        cuf = _flat_1d(_to_dt(cue, dev, torch.int32))
        return ops.compute_swa_slot_in_flat_from_cu(cuf, pfd[:wB], num_tokens=slf, **kw)
    p1, r1 = _flat_1d(_to_dt(pos, dev, torch.long)), _flat_1d(
        _to_dt(req, dev, torch.long)
    )
    return ops.compute_swa_slot_in_flat(p1, r1, pfd, **kw)


def _plan_swa_slots(attn, dev, frame, toks, pool, r, off, hp, spec, reuse=(), mb=0):
    ctx, win, (_, B, _, _, _) = attn._cp_ctx, attn.window_size, frame
    pos, req, pf_slot, pf_host, inp = toks
    bt_swa, eb, tpb_s = pool
    sle, gr, cs, cg, tail = spec
    ei, ep = _eff_host_lens(ctx, frame[0], *hp, inp, pf_host, B)
    cap = dev.type == "cuda" and is_cuda_stream_capturing()
    pl = _plan_ragged(frame, dev, win, r, cap, off, ei, ep, sle, gr, cg, tail)
    cm = cc = sf = None
    if off:
        rm, rc = reuse if reuse else (None, None)
        cm, cc = _resolve_swa_cache_read_slots(
            attn, bt_swa, cs, cg, eb, tpb_s, cap, win, ep, B, rm, rc
        )
        M, base = (pl.N + pl.gather_len_max, pl.N) if mb else (0, 0)
        sf = _compute_swa_slot_in_flat(
            frame, pos, req, pf_slot, M, win, base, pl.cu_swa, dev
        )
    return ei, ep, pl, cm, cc, sf


def _resolve_cp_varlen_frame(ctx, B, sl, cu, inp, pf, dev, *, req_global: bool):
    ini, pfi = _to_dt(inp, dev, torch.int32), _to_dt(pf, dev, torch.int32)
    qsl = _to_dt(cu, dev, torch.int32, True)
    if ctx is None or ctx.cp_size <= 1 or (req_global and not _has_cp_global(ctx)):
        return (False, B, qsl, (pfi + ini).contiguous(), sl), qsl, ini, pfi
    ing = _flat_1d(_to_dt(ctx.input_lengths_global, dev, torch.int32))
    wB, gcu = int(ing.numel()), ctx.cu_seqlens_global
    wq = (
        _flat_1d(_to_dt(gcu, dev, torch.int32, True))
        if gcu is not None
        else F.pad(torch.cumsum(ing, 0, dtype=torch.int32), (1, 0)).contiguous()
    )
    out = (True, wB, wq, (pfi[:wB] + ing).contiguous(), int(ctx.seq_len_full))
    return out, qsl, ini, pfi


def _run_combine_swa_indices(cp_on, ctx, qsl, swa_sl, swa_gl, req, pf, **kw):
    sp_int = int(kw.pop("sp_int", 0))
    if cp_on:
        gpos, rq, p = _flat_1d(ctx.global_positions), _flat_1d(req), _flat_1d(pf)
        fn = _swa_ops().combine_topk_swa_indices_cp
        ck = dict(global_positions=gpos, sp_int=sp_int, req_id_per_token=rq)
        return fn(**ck, prefix_lengths=p, **kw)
    fn = _swa_ops().combine_topk_swa_indices
    return fn(query_start_loc=qsl, seq_lens=swa_sl, gather_lens=swa_gl, **kw)


def _extract_reuse_cache_slots(
    reuse: PrefillMeta, cp_on: bool, ctx: Optional[CPContext]
):
    rs, cp_ok = reuse.swa_meta, (not cp_on or _has_cp_global(ctx))
    if rs is not None and rs.cache_slot_mapping is not None and cp_ok:
        return rs.cache_slot_mapping, rs.cache_compaction
    sub = reuse.csa_meta or reuse.hca_meta
    rw = sub.workspace_meta if sub is not None else None
    if rw is not None and rw.swa_cache_slot_mapping is not None:
        return rw.swa_cache_slot_mapping, rw.swa_cache_compaction
    return None, None


def _host_opt_kw(**kw) -> Dict[str, Any]:
    return kw if any(v is not None for v in kw.values()) else {}


def validate_reusable_prefill_common(
    self,
    common,
    *,
    seqlen,
    seqlen_full,
    rd,
    device,
    cp_ctx,
    sp_int,
    win,
    sp_per_req,
    cu_seqlens,
    input_lengths,
    prefix_lengths,
    position_ids,
    req_id_per_token,
) -> None:
    """Validate that a previously built common ``PrefillMeta`` matches this layout."""
    del self
    r, c, msg = common.row_seqlens_full, common, "cannot reuse prefill common metadata"
    ha = (c.seqlen, c.seqlen_full, c.rd, c.device, c.sp_int)
    hb = (seqlen, seqlen_full, rd, device, sp_int)
    bsz_ok = c.batch_size == int(cu_seqlens.numel() - 1)
    b1 = c.cp_ctx is not cp_ctx or not c.use_varlen or ha != hb
    b2 = c.topk_idxs.shape[-1] != win or r.shape != (1,) or r.dtype != torch.long
    b3 = r.device != device or c.swa_meta is None or not bsz_ok
    if b1 or b2 or b3:
        raise ValueError(f"{msg}: layout or request context changed")
    for n, cv, pv in (
        ("sp_per_req", sp_per_req, c.sp_per_req),
        ("cu_seqlens", cu_seqlens, c.cu_seqlens),
        ("input_lengths", input_lengths, c.input_lengths),
        ("prefix_lengths", prefix_lengths, c.prefix_lengths),
        ("position_ids", position_ids, c.position_ids),
        ("req_id_per_token", req_id_per_token, c.req_id_per_token),
    ):
        if not _same_storage_view(cv, pv):
            raise ValueError(f"{msg}: {n} storage/view changed")


def build_shared_prefill_meta(
    self,
    x,
    positions,
    sp_per_req=None,
    cu_seqlens=None,
    batch_size=1,
    input_lengths=None,
    prefix_lengths=None,
    position_ids=None,
    req_id_per_token=None,
    max_seqlen_q=0,
    any_cont=None,
    host_input_lengths=None,
    host_input_lengths_global=None,
    host_prefix_lengths=None,
    reuse_common_meta=None,
    reuse_freqs_meta=None,
) -> PrefillMeta:
    """Build layer-shared prefill metadata for a representative attention layer."""
    sl, rd, dev = int(x.shape[0]), self.rope_head_dim, x.device
    win, ctx, r = self.window_size, self._cp_ctx, self.compress_ratio
    cp_on = ctx is not None and ctx.cp_size > 1
    p0 = positions.reshape(-1)[0].item() if torch.is_tensor(positions) else positions
    sp_int, sl_f = int(p0), (ctx.seq_len_full if cp_on else sl)
    rt = (cu_seqlens, input_lengths, prefix_lengths, position_ids, req_id_per_token)
    assert None not in rt and sp_per_req is not None
    assert batch_size > 0 and max_seqlen_q > 0
    cu, inp, pf, pos, req, spr = _flatten_varlen(sl, batch_size, *rt, sp_per_req)
    h_raw = (host_input_lengths, host_input_lengths_global, host_prefix_lengths)
    hi, hg, hp = _resolve_host_lengths(ctx, cp_on, cu, inp, pf, h_raw)
    if hi is not None and sum(int(v) for v in hi) != sl:
        raise ValueError(
            f"host_input_lengths must sum to local seqlen ({sl}), got {hi}"
        )
    any_c = _resolve_any_cont(any_cont, reuse_common_meta, hp, batch_size, pf)
    rc, rf_m = reuse_common_meta, reuse_freqs_meta
    if None not in (rc, rf_m) and rf_m.freqs_cis_source_id == id(self.freqs_cis):
        pose, fc = None, rf_m.freqs_cis
    else:
        pose = _flat_1d(_to_dt(ctx.global_positions, dev, torch.long)) if cp_on else pos
        p_fc = _to_dt(pose, self.freqs_cis.device, torch.long)
        fc = self.freqs_cis.index_select(0, p_fc)
    vkw = dict(zip(_VARLEN_META_KEYS[2:7], (cu, inp, pf, pos, req)))
    hkw = dict(zip(_HOST_KEYS, (hi, hg, hp)))
    if rc is None:
        with record_function_range("dsv4.fp8.meta.varlen.freqs_topk"):
            gcu = ctx.cu_seqlens_global if cp_on else None
            cuk = _flat_1d(_to_dt(gcu, dev, torch.int32)) if gcu is not None else cu
            fn_tk = _swa_ops().compute_window_topk_and_length_varlen
            tki, tkl = fn_tk(win, cuk, pose, pf, req)
        skw = dict(seqlen=sl, device=dev, any_cont=any_c, batch_size=batch_size)
        swam = self._build_swa_prefill_meta_varlen(
            **skw, topk_length_kv_full=tkl, **vkw, **hkw
        )
        rf = torch.full((1,), sl_f, device=dev, dtype=torch.long)
    else:
        if r == 0:
            raise ValueError(
                "SWA-only metadata must be the common source, not a reuse target"
            )
        v_kw = dict(seqlen=sl, seqlen_full=sl_f, rd=rd, device=dev, cp_ctx=ctx)
        self._validate_reusable_prefill_common(
            rc, **v_kw, sp_int=sp_int, win=win, sp_per_req=spr, **vkw
        )
        tki, any_c, rf, sw = rc.topk_idxs, rc.any_cont, rc.row_seqlens_full, rc.swa_meta
        s3 = (sw.slot_mapping, sw.query_start_loc, sw.combined_seq_lens)
        sc = sw.slot_compaction
        swam = SwaPrefillMeta(*s3, sw.topk_length_kv_full, slot_compaction=sc)
    self._ensure_freqs_cis_bound()
    rm, rcp = (
        _extract_reuse_cache_slots(rc, cp_on, ctx) if rc is not None else (None, None)
    )
    b_kw = dict(use_varlen=True, batch_size=batch_size, sp_per_req=spr)
    c_kw = dict(max_seqlen_q=max_seqlen_q, has_prefix=any_c)
    r_kw = dict(reuse_swa_cache_slot_mapping=rm, reuse_swa_cache_compaction=rcp)
    ckw = {**vkw, **hkw, **b_kw, **c_kw, **r_kw}
    fn = self._build_csa_prefill_meta if r == 4 else self._build_hca_prefill_meta
    sub = fn(sl, sp_int, dev, **ckw) if r in (4, 128) else None
    p1 = (sl, sl_f, rd, dev, ctx, cp_on, fc, tki, sp_int, any_c, rf, True, spr)
    p2 = (cu, batch_size, inp, pf, pos, req, max_seqlen_q, swam)
    p3 = (sub if r == 4 else None, sub if r == 128 else None, None, id(self.freqs_cis))
    return PrefillMeta(*p1, *p2, *p3)


def prepare_main_compressor_meta(self, a: dict, cpon: bool, ein=None):
    """Prepare compressor prefill metadata for CP or local varlen layouts."""
    comp, dev, hp = self.compressor, a["device"], a["host_prefix_lengths"]
    hi = a["host_input_lengths"] if ein is None else ein
    ex = _host_opt_kw(prefix_lengths_host=hp, host_input_lengths=hi)
    if cpon:
        cpos, cb, css, ccu = _cp.build_cp_full_prefill_positions(self._cp_ctx, dev)
        ckw = dict(has_prefix=a["has_prefix"], is_batched=True)
        return comp.prepare_metadata(
            cpos, cb, **ckw, seq_start_per_req=css, cu_seq_per_req=ccu, **ex
        )
    pk = {k: a[k] for k in _CMP_PREP_KEYS}
    pargs = _cmp.build_prepare_metadata_args(
        device=dev, seq_start_per_req=a["sp_per_req"], **pk
    )
    return comp.prepare_metadata(**pargs, **ex)


def build_compressed_submeta(
    self,
    with_idx: bool,
    seqlen,
    sp_int,
    device,
    *,
    use_varlen,
    batch_size=1,
    cu_seqlens=None,
    input_lengths=None,
    prefix_lengths=None,
    sp_per_req=None,
    position_ids=None,
    req_id_per_token=None,
    max_seqlen_q=0,
    has_prefix,
    host_input_lengths=None,
    host_input_lengths_global=None,
    host_prefix_lengths=None,
    reuse_swa_cache_slot_mapping=None,
    reuse_swa_cache_compaction=None,
):
    """Build ``CsaPrefillMeta`` or ``HcaPrefillMeta`` from prefill layout args."""
    a = locals()
    sl, dev = seqlen, device
    spr, hpf, hi = sp_per_req, has_prefix, host_input_lengths
    hg, hp = host_input_lengths_global, host_prefix_lengths
    kw = {k: a[k] for k in _VARLEN_META_KEYS}
    ckw = dict(kw, sp_per_req=spr, host_prefix_lengths=hp)
    cpon = self._cp_ctx is not None and self._cp_ctx.cp_size > 1
    ein = hg if cpon else hi
    idx_m = None
    if with_idx or cpon:
        self._set_compressor_pool_context()
        try:
            if with_idx:
                bt_map, ix = self._block_tables_by_type, self.indexer
                ibt = (
                    bt_map[_kv.INDEXER_KV]
                    if (bt_map is not None and _kv.INDEXER_KV in bt_map)
                    else None
                )
                iex = _host_opt_kw(host_input_lengths=hi, host_prefix_lengths=hp)
                keb = self._pool_entries_per_block(_kv.INDEXER_KV)
                dkw = dict(bsz=1, seqlen=sl, sp_int=sp_int, device=dev)
                idx_m = ix.prepare(
                    **dkw, kv_block_table=ibt, kv_eb=keb, has_prefix=hpf, **kw, **iex
                )
            cmp_m = self._prepare_main_compressor_meta(a, cpon, ein)
        finally:
            self._clear_compressor_pool_context()
    else:
        cmp_m = self._build_compressor_meta(
            sl, sp_int, dev, **ckw, has_prefix=hpf, host_input_lengths=hi
        )
    rkw = dict(
        reuse_swa_cache_slot_mapping=reuse_swa_cache_slot_mapping,
        reuse_swa_cache_compaction=reuse_swa_cache_compaction,
    )
    wsm = self._build_workspace_meta(
        sl, sp_int, dev, not with_idx, **ckw, host_input_lengths=ein, **rkw
    )
    return CsaPrefillMeta(idx_m, cmp_m, wsm) if with_idx else HcaPrefillMeta(cmp_m, wsm)


def build_workspace_meta(
    self,
    seqlen,
    sp_int,
    device,
    with_dense_cmp_topk,
    *,
    use_varlen,
    batch_size=1,
    cu_seqlens=None,
    input_lengths=None,
    prefix_lengths=None,
    sp_per_req=None,
    position_ids=None,
    req_id_per_token=None,
    max_seqlen_q=0,
    host_input_lengths=None,
    host_prefix_lengths=None,
    reuse_swa_cache_slot_mapping=None,
    reuse_swa_cache_compaction=None,
) -> Optional[WorkspaceMeta]:
    """Build ragged/workspace pool-read and gather metadata for CSA/HCA prefill."""
    del sp_int, sp_per_req, max_seqlen_q
    r, bt_map = self.compress_ratio, self._block_tables_by_type
    if r not in (4, 128) or bt_map is None:
        return None
    sbt, seb = _swa_pool_ready(self)
    cat = _kv.CSA_KV if r == 4 else _kv.HCA_KV
    cbt, ceb = (
        bt_map[cat] if cat in bt_map else None,
        self._pool_entries_per_block(cat),
    )
    if sbt is None or cbt is None or cbt.numel() == 0 or ceb <= 0:
        return None
    if not use_varlen:
        raise RuntimeError("DSV4 FP8 prefill requires varlen metadata")
    reqs = (cu_seqlens, input_lengths, prefix_lengths, position_ids, req_id_per_token)
    assert None not in reqs
    cu, inp, pf, pos, req, _ = _flatten_varlen(seqlen, batch_size, *reqs)
    win, dev, ctx = self.window_size, device, self._cp_ctx
    frame, qsl, _, spi = _resolve_cp_varlen_frame(
        ctx, batch_size, seqlen, cu, inp, pf, dev, req_global=False
    )
    cp_on, B, _, stot, slf = frame
    Nr, Pr = stot // r, torch.clamp_max(spi, win - 1)
    gr = (stot - spi) + Pr
    tpb_c = _kvu.require_pool_tokens_per_block(self._kv_cache, tag=cat)
    tpb_s = _kvu.require_pool_tokens_per_block(self._kv_cache, tag=_kv.SWA_KV)
    sb32 = _to_dt(sbt[:B], dev, torch.int32, True)
    cb32 = _to_dt(cbt[:B], dev, torch.int32, True)
    sp_c, pr_c = spi.contiguous(), Pr.contiguous()
    toks, pool = (pos, req, pf, pf, inp), (sb32, seb, tpb_s)
    spec = (slf if cp_on else seqlen, gr, sp_c, pr_c, (Nr, int(cbt.shape[1]), tpb_c))
    hp_t = (host_input_lengths, host_prefix_lengths)
    r_t = (reuse_swa_cache_slot_mapping, reuse_swa_cache_compaction)
    _, _, pl, smap, scomp, nks = _plan_swa_slots(
        self, dev, frame, toks, pool, r, True, hp_t, spec, r_t, 1
    )
    M = pl.N + pl.gather_len_max
    ar = torch.arange(pl.N, device=dev, dtype=torch.int32)
    dtk = ar.view(1, pl.N).expand(seqlen, pl.N) if with_dense_cmp_topk else None
    sh = bool(ctx.kv_cache_sharded) if ctx is not None else False
    otpb = _kvu.pool_physical_tokens_per_block(self._kv_cache, cat) if sh else 0
    hsh = sh and pf.numel() > 0
    nl_t = _to_dt(Nr, dev, torch.long, True) if hsh else None
    obs = (otpb // r) if (otpb > 0 and otpb % r == 0) else None
    ck = dict(cp_ctx=ctx, kv_cache_sharded=sh, per_req_total_kv_lens=nl_t)
    tkv = pl.total_cmp_tokens if hsh else None
    crd = _pr.make_compressed_k_pool_reader(
        **ck, block_size=ceb, owner_block_size=obs, total_kv_len=tkv
    )
    a1 = (M, pl.N, seb, ceb, sb32, cb32)
    a2 = (stot.contiguous(), Nr.contiguous(), gr.contiguous())
    b = (sp_c, pr_c, qsl, dtk, nks, crd, False, smap, scomp)
    tail = ({} if with_dense_cmp_topk else None, *pl.ws_tail())
    return WorkspaceMeta(*a1, *a2, *b, *tail)


def build_compressor_meta(
    self,
    seqlen,
    sp_int,
    device,
    *,
    use_varlen,
    batch_size=1,
    cu_seqlens=None,
    input_lengths=None,
    prefix_lengths=None,
    sp_per_req=None,
    position_ids=None,
    req_id_per_token=None,
    max_seqlen_q=0,
    has_prefix,
    host_input_lengths=None,
    host_prefix_lengths=None,
):
    """Bind compressor pools and prepare standalone main-compressor metadata."""
    del batch_size, input_lengths, prefix_lengths, max_seqlen_q
    args = locals()
    self._set_compressor_pool_context()
    try:
        return self._prepare_main_compressor_meta(args, False)
    finally:
        self._clear_compressor_pool_context()


def build_swa_prefill_meta_varlen(
    self,
    *,
    seqlen,
    device,
    any_cont,
    batch_size,
    cu_seqlens,
    input_lengths,
    prefix_lengths,
    position_ids,
    req_id_per_token,
    topk_length_kv_full=None,
    host_input_lengths=None,
    host_input_lengths_global=None,
    host_prefix_lengths=None,
) -> SwaPrefillMeta:
    """Build SWA slot-mapping and optional concat-gather metadata for varlen prefill."""
    reqs = (cu_seqlens, input_lengths, prefix_lengths, position_ids, req_id_per_token)
    cu, inp, pf, pos, req, _ = _flatten_varlen(seqlen, batch_size, *reqs)
    win, dev = self.window_size, device
    if topk_length_kv_full is None:
        p_g = _to_dt(pf, dev, torch.int32).gather(0, _to_dt(req, dev, torch.long))
        topk_length_kv_full = torch.clamp(
            _to_dt(pos, dev, torch.int32) - p_g + 1, max=win
        )
    else:
        assert topk_length_kv_full.numel() == seqlen
    bt, eb = _swa_pool_ready(self)
    if bt is None:
        return SwaPrefillMeta(topk_length_kv_full=topk_length_kv_full)
    tpb = _kvu.require_pool_tokens_per_block(self._kv_cache, tag=_kv.SWA_KV)
    frame, qsl, ini, pfi = _resolve_cp_varlen_frame(
        self._cp_ctx, batch_size, seqlen, cu, inp, pf, dev, req_global=True
    )
    cp_w, wB, w_qsl, w_seq, w_n = frame
    bt_swa = _to_dt(bt[:wB], dev, torch.int32, True)
    s1 = dict(block_table=bt_swa, query_start_loc=w_qsl, seq_lens=w_seq, num_tokens=w_n)
    s2 = dict(pool_entries_per_block=eb, ring_entries=eb)
    smap = _swa_ops().compute_swa_slot_mapping(
        **s1, **s2, tokens_per_block_for_block_table=tpb
    )
    tag = "swa.quantize_and_insert_cp_byte.slot_mapping"
    scomp = self._build_swa_cp_byte_compaction(smap, eb, tag, "skip_minus_one")
    comb_seq = (pfi + ini).contiguous()
    if self.compress_ratio != 0:
        return SwaPrefillMeta(
            smap, qsl, comb_seq, topk_length_kv_full, slot_compaction=scomp
        )
    cg_all = _swa_ops().compute_prefill_gather_lens(w_seq, w_qsl, win)
    cseq_p = pfi[:wB].contiguous() if any_cont else None
    cg_p = torch.clamp_max(cseq_p, win - 1).contiguous() if cseq_p is not None else None
    hi_arg = host_input_lengths_global if cp_w else host_input_lengths
    toks, pool = (pos, req, pfi, pfi, inp), (bt_swa, eb, tpb)
    spec, hp_t = (w_n, cg_all, cseq_p, cg_p, None), (hi_arg, host_prefix_lengths)
    _, _, pl, cm, cc, sf = _plan_swa_slots(
        self, dev, frame, toks, pool, 0, any_cont, hp_t, spec
    )
    ci = cl = None
    if any_cont:
        etk = torch.empty((seqlen, 0), dtype=torch.int32, device=dev)
        ck1 = dict(topk_indices=etk, window_size=win, compress_ratio=1)
        ck2 = dict(topk=0, M=0, N=0, cu_swa_offsets=pl.cu_swa)
        ci, cl = _run_combine_swa_indices(
            cp_w, self._cp_ctx, qsl, comb_seq, cg_all, req, pfi, **ck1, **ck2
        )
    a = (smap, qsl, comb_seq, topk_length_kv_full, cg_all, pl.gather_len_max)
    b = (max(pl.gather_len_max, 1), cseq_p, cg_p, int(bool(any_cont)), ci, cl, sf)
    c = (cm, scomp, cc, pl.swa_cu_tiles, pl.swa_total_tiles, pl.total_ws_rows)
    return SwaPrefillMeta(*a, *b, *c, pl.cu_swa, pl.cu_swa_cpu)


def build_and_propagate_prefill_meta_fp8(
    v4: "V4Transformer",
    x_first_layer: torch.Tensor,
    start_pos: int,
    kv_cache,
    block_tables_by_type,
    *,
    sp_per_req: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    batch_size: int = 1,
    input_lengths: Optional[torch.Tensor] = None,
    prefix_lengths: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    req_id_per_token: Optional[torch.Tensor] = None,
    max_seqlen_q: int = 0,
    any_cont: Optional[bool] = None,
    host_input_lengths: Optional[Tuple[int, ...]] = None,
    host_input_lengths_global: Optional[Tuple[int, ...]] = None,
    host_prefix_lengths: Optional[Tuple[int, ...]] = None,
    workspace: "PrefillWorkspace",
) -> None:
    """Build layer-invariant prefill metadata once per ``compress_ratio`` bucket."""
    t1 = (sp_per_req, cu_seqlens, input_lengths)
    t2 = (prefix_lengths, position_ids, req_id_per_token)
    kw: Dict[str, Any] = dict(zip(_BUILD_OPT_KEYS, [_flat_opt(v) for v in (*t1, *t2)]))
    hk = (host_input_lengths, host_input_lengths_global, host_prefix_lengths)
    kw.update(zip(_HOST_KEYS, hk))
    kw.update(batch_size=batch_size, max_seqlen_q=max_seqlen_q, any_cont=any_cont)
    attns = [ly.attn for ly in v4.layers if ly.attn is not None]
    reps: Dict[int, Any] = {}
    for attn in attns:
        reps.setdefault(int(attn.compress_ratio), attn)
    ratios = ([0] if 0 in reps else []) + [r for r in reps if r != 0]

    meta_by_ratio: Dict[int, PrefillMeta] = {}
    reusable_common: Optional[PrefillMeta] = None
    reusable_freqs: Dict[bool, PrefillMeta] = {}
    with record_function_range("dsv4.fp8.prefill_meta.build_all_ratios"):
        for r in ratios:
            compressed = r != 0
            with bind_attn_cache(reps[r], kv_cache, block_tables_by_type):
                with record_function_range(f"dsv4.fp8.prefill_meta.ratio_{r}"):
                    rf = (
                        reusable_freqs[compressed]
                        if compressed in reusable_freqs
                        else None
                    )
                    fn = reps[r]._build_shared_prefill_meta
                    meta = fn(
                        x_first_layer,
                        start_pos,
                        **kw,
                        reuse_common_meta=reusable_common,
                        reuse_freqs_meta=rf,
                    )
                    meta_by_ratio[r] = meta._replace(workspace=workspace)
            if reusable_common is None:
                reusable_common = meta_by_ratio[r]
            reusable_freqs.setdefault(compressed, meta_by_ratio[r])

    with record_function_range("dsv4.fp8.prefill_meta.propagate"):
        for attn in attns:
            attn._ensure_freqs_cis_bound()
            r = int(attn.compress_ratio)
            attn._set_prefill_meta_shared(
                meta_by_ratio[r] if r in meta_by_ratio else None
            )


def clear_prefill_meta_shared_fp8(v4: "V4Transformer") -> None:
    """Clear per-layer ``_prefill_meta_shared`` slots after prefill forward."""
    for layer in v4.layers:
        if layer.attn is not None:
            layer.attn._set_prefill_meta_shared(None)
