"""Per-iteration compressed-K pool reader for DSV4 prefill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = tl = None
    _TRITON_AVAILABLE = False

from rtp_llm.models_py.distributed.collective_torch import all_gather
from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.cp import (  # noqa: F401
    CPContext,
    cp_padded_local_kv_lens,
)
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as _sd
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_prefetch import _acquire_cp_buffer
from rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton import (
    try_restore_dequantize_scatter_packed_k_cache_flat,
)

ENTRY_BYTES = _sd.ENTRY_BYTES


class CompressedKPoolReader:
    def fill(self, **kw) -> None:
        raise NotImplementedError


class LocalPoolReader(CompressedKPoolReader):
    def fill(self, **kw) -> None:
        a = (kw["out"], kw["k_cache"], kw["seq_lens"], kw["gather_lens"])
        b = (kw["block_table"], kw["block_size"], kw["offset"])
        cud = kw["cu_dst_offsets"] if "cu_dst_offsets" in kw else None
        mth = kw["max_tokens_hint"] if "max_tokens_hint" in kw else 0
        _sd.dequantize_and_gather_k_cache(
            *a, *b, cu_dst_offsets=cud, max_tokens_hint=mth
        )


def _lp_la(rq: torch.Tensor, c: CPContext, obs: int, lp=None, la=None):
    dev, cs, cr = rq.device, c.cp_size, c.cp_rank
    lp = _cp.cp_padded_local_kv_lens(rq, cs, obs) if lp is None else lp
    la = _cp.cp_actual_owned_kv_lens(rq, cs, obs, cr) if la is None else la
    return lp.to(device=dev, dtype=torch.int32), la.to(device=dev, dtype=torch.int32)


@dataclass
class CPShardConfig:
    cp_ctx: CPContext
    per_req_total_kv_lens: torch.Tensor
    restore_indices: torch.Tensor
    block_size: int
    total_local_kv: int
    owner_block_size: int = 0
    seq_lens_total: int | None = None
    local_seq_lens_padded: torch.Tensor | None = None
    local_seq_lens_actual: torch.Tensor | None = None
    max_local_seq_len_padded: int = 0
    has_local_seq_len_actual: bool | None = None

    def __post_init__(self) -> None:
        self.owner_block_size = obs = int(self.owner_block_size or self.block_size)
        ri, slt = self.restore_indices, self.seq_lens_total
        self.seq_lens_total = st = int(ri.numel() if slt is None else slt)
        if st < 0 or int(ri.numel()) != st:
            raise ValueError(
                f"invalid restore_indices/seq_lens_total: {ri.numel()} vs {st}"
            )
        lpp, lpa = self.local_seq_lens_padded, self.local_seq_lens_actual
        lp, la = _lp_la(self.per_req_total_kv_lens, self.cp_ctx, obs, lpp, lpa)
        self.local_seq_lens_padded, self.local_seq_lens_actual = lp, la
        if self.max_local_seq_len_padded == 0 or self.has_local_seq_len_actual is None:
            n = int(lp.numel())
            if n > 1 and lp.is_cuda and la.numel() > 0 and la.is_cuda:
                s2 = torch.stack([lp.max().to(torch.int64), la.max().to(torch.int64)])
                mp, ma = (int(x) for x in s2.tolist())
            else:
                v = self.total_local_kv if n == 1 else (lp.max().item() if n else 0)
                mp, ma = int(v), (int(la.max().item()) if la.numel() else 0)
            self.max_local_seq_len_padded = self.max_local_seq_len_padded or mp
            if self.has_local_seq_len_actual is None:
                self.has_local_seq_len_actual = ma > 0


@dataclass
class CPShardedPoolReadHandle:
    local_flat: torch.Tensor
    gathered: torch.Tensor
    work: Any
    completion_event: torch.cuda.Event
    stream: torch.cuda.Stream
    producer_stream: torch.cuda.Stream
    out: torch.Tensor
    seq_lens: torch.Tensor
    offset: int
    cu_dst_offsets: torch.Tensor | None = None
    done_event: torch.cuda.Event | None = None
    work_waited: bool = False


class CPShardedPoolReader(CompressedKPoolReader):
    def __init__(self, shard_config: CPShardConfig) -> None:
        self.cfg = shard_config

    def _tp_all_gather(self, lf, dev, key, stream=None):
        prof = "dsv4.cp.all_gather.pool_reader.gather_cmp"
        kw = {
            "stream": stream,
            "ag_fn": all_gather,
            "allow_into": _cp.direct_collective_enabled(),
            "err_pfx": "CP pool reader",
        }
        return _sd._cp_tp_all_gather(
            lf, dev, self.cfg.cp_ctx.cp_size, ENTRY_BYTES, key, prof, **kw
        )

    def _prep(self, kw, key, stream=None):
        self._validate_call(kw["block_size"], kw["gather_lens"])
        dev, bt, bs = kw["out"].device, kw["block_table"], kw["block_size"]
        a = {"k_cache": kw["k_cache"], "block_table": bt, "block_size": bs}
        lf = self._build_local_flat(**a, device=dev)
        return lf, self._tp_all_gather(lf, dev, key, stream=stream)

    def fill(self, **kw) -> None:
        _, gat = self._prep(kw, "pool_reader.sync.gathered")
        cud = kw["cu_dst_offsets"] if "cu_dst_offsets" in kw else None
        self._restore_dequant_scatter(
            gat, kw["out"], kw["seq_lens"], kw["offset"], cu_dst_offsets=cud
        )

    def build_local_flat(
        self, *, k_cache, block_table, block_size, gather_lens=None, device=None
    ) -> torch.Tensor:
        self._validate_call(block_size, gather_lens)
        dev = k_cache.device if device is None else device
        return self._build_local_flat(
            k_cache=k_cache, block_table=block_table, block_size=block_size, device=dev
        )

    def start_fill_async(self, **kw) -> CPShardedPoolReadHandle | None:
        self._validate_call(kw["block_size"], kw["gather_lens"])
        st, out = kw["stream"], kw["out"]
        ok = st is not None and out.is_cuda and torch.distributed.is_initialized()
        if not ok or torch.cuda.is_current_stream_capturing():
            return None
        lf, (gat, work, ev, cur) = self._prep(kw, "pool_reader.async.gathered", st)
        sl, off = kw["seq_lens"], kw["offset"]
        cud = kw["cu_dst_offsets"] if "cu_dst_offsets" in kw else None
        return CPShardedPoolReadHandle(lf, gat, work, ev, st, cur, out, sl, off, cud)

    def prepare_fill_async(self, handle, *, stream, cu_dst_offsets=None) -> None:
        if handle.done_event is not None:
            return
        if stream is None:
            raise ValueError("prepare_fill_async requires an explicit stream")
        h = handle
        cu_eff = h.cu_dst_offsets if cu_dst_offsets is None else cu_dst_offsets
        stream.wait_stream(torch.cuda.current_stream(h.out.device))
        with torch.cuda.stream(stream):
            stream.wait_event(h.completion_event)
            with record_function_range(
                "dsv4.cp.all_gather.pool_reader.gather_cmp.wait_work"
            ):
                self._wait_fill_work_once(h)
            try:
                self._restore_dequant_scatter(
                    h.gathered, h.out, h.seq_lens, h.offset, cu_dst_offsets=cu_eff
                )
            finally:
                try:
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    h.done_event = ev
                except Exception:
                    stream.synchronize()
                    raise

    def wait_fill_async(self, h: CPShardedPoolReadHandle) -> None:
        cur = torch.cuda.current_stream(h.out.device)
        ev = h.done_event or h.completion_event
        cur.wait_event(ev)
        if h.producer_stream != cur:
            h.producer_stream.wait_event(ev)
        if h.done_event is not None:
            h.stream.wait_event(h.done_event)
        self._wait_fill_work_once(h)

    @staticmethod
    def _wait_fill_work_once(h: CPShardedPoolReadHandle) -> None:
        if not h.work_waited:
            if h.work is not None:
                h.work.wait()
            h.work_waited = True

    def _validate_call(self, block_size: int, gather_lens) -> None:
        if self.cfg.block_size != block_size:
            raise ValueError(
                f"block_size mismatch: cfg={self.cfg.block_size} call={block_size}"
            )
        if gather_lens is not None:
            raise NotImplementedError(
                "CPShardedPoolReader does not support gather_lens yet; pass full seq_lens."
            )

    def _build_local_flat(
        self, *, k_cache, block_table, block_size, device
    ) -> torch.Tensor:
        c, kc, bt, bs = self.cfg, k_cache, block_table, block_size
        lp, la = c.local_seq_lens_padded.to(device=device), c.local_seq_lens_actual.to(
            device=device
        )
        has_act = bool(c.has_local_seq_len_actual)
        if _sd.cp_direct_flat_pack_enabled():
            lf = _acquire_cp_buffer(
                device,
                "pool_reader.local_flat",
                (c.total_local_kv, ENTRY_BYTES),
                allow_grow=_cp.direct_collective_enabled(),
            )
            if _sd.try_gather_k_cache_packed_to_flat(
                lf, kc, bt, lp, la, block_size=bs, has_actual_tokens=has_act
            ):
                return lf
        sh = (int(lp.shape[0]), c.max_local_seq_len_padded, ENTRY_BYTES)
        packed = torch.zeros(sh, dtype=torch.uint8, device=device)
        if packed.shape[1] > 0 and has_act:
            _sd.gather_k_cache_packed(packed, kc, la, None, bt, bs, 0)
        return _pack_padded_to_flat(packed, lp, c.total_local_kv, ENTRY_BYTES)

    def _restore_dequant_scatter(
        self, gathered, out, seq_lens, offset, *, cu_dst_offsets=None
    ) -> None:
        c, g, sl, cud = self.cfg, gathered, seq_lens, cu_dst_offsets
        bn = int(c.per_req_total_kv_lens.numel())
        if int(sl.numel()) != bn:
            raise ValueError(
                f"restore seq_lens batch ({sl.numel()}) != configured ({bn})"
            )
        with record_function_range("dsv4.cp.all_gather.pool_reader.gather_cmp.restore"):
            kw = {"seq_lens_total": int(c.seq_lens_total), "cu_dst_offsets": cud}
            fn = try_restore_dequantize_scatter_packed_k_cache_flat
            if fn(out, g, c.restore_indices, sl, offset, **kw):
                return
            rp = g[c.restore_indices].contiguous()
            dt, dev = out.dtype, out.device
            restored = torch.empty((rp.shape[0], out.shape[-1]), dtype=dt, device=dev)
            _sd.dequantize_packed_k_cache_flat(restored, rp)
            _scatter_flat_to_workspace(restored, out, sl, offset, cu_dst_offsets=cud)


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["total", "bsz", "D", "off", "s0", "s1", "o0", "o1"])
    def _scatter_flat_to_workspace_kernel(
        src_p,
        dst_p,
        len_p,
        cu_p,
        total,
        bsz,
        D,
        off,
        s0,
        s1,
        o0,
        o1,
        TM: tl.constexpr,
        BD: tl.constexpr,
        BB: tl.constexpr,
        SCAT: tl.constexpr,
        HCU: tl.constexpr,
    ):
        to = tl.program_id(0).to(tl.int64) * TM + tl.arange(0, TM)
        tv = to < total
        bo = tl.arange(0, BB)
        ln = tl.load(len_p + bo, mask=bo < bsz, other=0).to(tl.int64)
        en = tl.cumsum(ln, axis=0)
        st = en - ln
        bi = tl.sum((to[:, None] >= en[None, :]).to(tl.int32), axis=1)
        vb = tv & (bi >= 0) & (bi < bsz)
        sb = tl.where(vb, bi, 0).to(tl.int64)
        ir = to - tl.sum(tl.where(bi[:, None] == bo[None, :], st[None, :], 0), axis=1)
        dc = tl.arange(0, BD)
        mk = (vb if SCAT else tv)[:, None] & (dc[None, :] < D)
        s0_ = s0.to(tl.int64)
        s1_ = s1.to(tl.int64)
        o0_ = o0.to(tl.int64)
        o1_ = o1.to(tl.int64)
        o64 = off.to(tl.int64)
        if SCAT:
            sp = src_p + to[:, None] * s0_ + dc[None, :]
            if HCU:
                db = tl.load(cu_p + sb, mask=vb, other=0).to(tl.int64)
                orow = (db + o64 + ir) * o0_
            else:
                orow = sb * o0_ + (o64 + ir) * o1_
            dp = dst_p + orow[:, None] + dc[None, :]
        else:
            sp = src_p + sb[:, None] * s0_ + ir[:, None] * s1_ + dc[None, :]
            dp = dst_p + to[:, None] * o0_ + dc[None, :]
        tl.store(dp, tl.load(sp, mask=mk, other=0), mask=mk)


def _flat_batch_and_local_idx(lens: torch.Tensor, total: int, device: torch.device):
    B, ll = int(lens.shape[0]), lens.to(device=device, dtype=torch.int64)
    idx = torch.arange(B, device=device, dtype=torch.int64)
    bi = torch.repeat_interleave(idx, ll, output_size=total)
    cs = torch.zeros(B, device=device, dtype=torch.int64)
    if B > 1:
        cs[1:] = torch.cumsum(ll[:-1], dim=0)
    tok = torch.arange(total, device=device, dtype=torch.int64)
    return bi, tok - cs.index_select(0, bi)


def _contig(t, dev):
    return (
        t if (t.device == dev and t.is_contiguous()) else t.to(device=dev).contiguous()
    )


def _pack_padded_to_flat(padded, lens, total: int, D: int) -> torch.Tensor:
    if total == 0:
        return torch.empty((0, D), dtype=padded.dtype, device=padded.device)
    dev, B = padded.device, int(lens.shape[0])
    if B == 1:
        return padded[0, :total, :].contiguous()
    ok = _TRITON_AVAILABLE and padded.is_cuda and padded.dim() == 3
    if ok and int(padded.stride(2)) == 1 and 0 < B <= 256 and 0 < D <= 2048:
        ld = _contig(lens, dev)
        out = torch.empty((total, D), dtype=padded.dtype, device=dev)
        a = (padded, out, ld, ld, total, B, D, 0)
        st = (int(padded.stride(0)), int(padded.stride(1)), int(out.stride(0)), 0)
        k = (triton.next_power_of_2(D), triton.next_power_of_2(B))
        _scatter_flat_to_workspace_kernel[(triton.cdiv(total, 8),)](
            *a, *st, TM=8, BD=k[0], BB=k[1], SCAT=False, HCU=False, num_warps=4
        )
        return out
    bi, si = _flat_batch_and_local_idx(lens, total, dev)
    return padded[bi, si]


def _scatter_flat_to_workspace(
    restored, out, seq_lens, offset: int, cu_dst_offsets=None
):
    if (total := int(restored.shape[0])) == 0:
        return
    dev, B = restored.device, int(seq_lens.shape[0])
    if cu_dst_offsets is None and B == 1:
        out[0, offset : offset + total, :].copy_(restored)
        return
    has_cu = cu_dst_offsets is not None
    if has_cu:
        assert out.dim() == 2 and int(cu_dst_offsets.numel()) >= B
    D = int(restored.shape[1]) if restored.dim() == 2 else 0
    ok_d = (has_cu and int(out.stride(1)) == 1) or (
        not has_cu and out.dim() == 3 and int(out.stride(2)) == 1
    )
    ok_t = _TRITON_AVAILABLE and restored.is_cuda and out.is_cuda and out.device == dev
    if (
        ok_t
        and ok_d
        and restored.dtype == out.dtype
        and restored.dim() == 2
        and int(restored.stride(1)) == 1
        and 0 < B <= 256
        and 0 < D <= 2048
    ):
        sl_d = _contig(seq_lens, dev)
        cu_d = _contig(cu_dst_offsets[:B], dev) if has_cu else sl_d
        a = (restored, out, sl_d, cu_d, total, B, D, int(offset))
        st = (
            int(restored.stride(0)),
            0,
            int(out.stride(0)),
            0 if has_cu else int(out.stride(1)),
        )
        k = (triton.next_power_of_2(D), triton.next_power_of_2(B))
        _scatter_flat_to_workspace_kernel[(triton.cdiv(total, 8),)](
            *a, *st, TM=8, BD=k[0], BB=k[1], SCAT=True, HCU=has_cu, num_warps=4
        )
        return
    bi, si = _flat_batch_and_local_idx(seq_lens, total, dev)
    if not has_cu:
        out.index_put_((bi, si + offset), restored, accumulate=False)
    else:
        dst = cu_dst_offsets[:B].to(device=dev, dtype=torch.int64).index_select(0, bi)
        out.index_copy_(0, dst + offset + si, restored)


def make_compressed_k_pool_reader(
    cp_ctx: CPContext | None,
    kv_cache_sharded: bool,
    per_req_total_kv_lens: torch.Tensor | None = None,
    block_size: int | None = None,
    owner_block_size: int | None = None,
    total_kv_len: int | None = None,
) -> CompressedKPoolReader:
    if not kv_cache_sharded or cp_ctx is None or cp_ctx.cp_size <= 1:
        return LocalPoolReader()
    if per_req_total_kv_lens is None or block_size is None:
        m = "kv_cache_sharded + cp_size>1 requires per_req_total_kv_lens and block_size"
        raise ValueError(m)
    req_n = int(per_req_total_kv_lens.numel())
    if (total_kv_len is not None and int(total_kv_len) <= 0) or req_n == 0:
        return LocalPoolReader()
    if (obs := int(owner_block_size or block_size)) <= 0:
        raise ValueError(f"owner_block_size must be positive, got {obs}")
    rq, dev = per_req_total_kv_lens, per_req_total_kv_lens.device
    if req_n == 1 and total_kv_len is not None:
        tot_h, cs, cr = int(total_kv_len), cp_ctx.cp_size, cp_ctx.cp_rank
        tot_loc = max_loc = _cp.cp_padded_local_kv_len(tot_h, cs, obs)
        act = _cp.cp_actual_owned_kv_len(tot_h, cs, obs, cr)
        has_act = act > 0
        lp, la = [
            torch.full((1,), v, dtype=torch.int32, device=dev) for v in (tot_loc, act)
        ]
    else:
        src = rq.to(dtype=torch.int64) if dev.type == "cpu" else rq
        lp, la = _lp_la(src, cp_ctx, obs)
        vs = [x.to(torch.int64) for x in (src.sum(), lp.sum(), lp.max(), la.max())]
        tot_raw, tot_loc, max_loc, max_act = (int(v) for v in torch.stack(vs).tolist())
        if (tot_h := int(total_kv_len) if total_kv_len is not None else tot_raw) <= 0:
            return LocalPoolReader()
        has_act = max_act > 0
    kw = {"total_kv_len": tot_h, "total_local_kv": tot_loc}
    res = _cp.build_kv_allgather_restore_indices(rq, cp_ctx.cp_size, obs, dev, **kw)
    p = (cp_ctx, rq, res, block_size, tot_loc, obs, tot_h)
    return CPShardedPoolReader(CPShardConfig(*p, lp, la, max_loc, has_act))
