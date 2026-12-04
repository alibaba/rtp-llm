"""Per-step decode attention metadata for DeepSeek-V4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv


@dataclass
class DSv4DecodeAttnMetadata:
    """Metadata produced once per decode step, consumed by every layer."""

    batch_size: int
    q_len_per_req: int
    total_tokens: int
    window_size: int
    head_dim: int
    swa_buffer_t_dim: int
    compressed_buffer_t_dim_per_ratio: Dict[int, int]
    start_pos: torch.Tensor
    slot_mapping_swa: torch.Tensor
    slot_mapping_compressed: Dict[int, torch.Tensor]
    topk_window_idxs: torch.Tensor
    topk_buffer_compressed: torch.Tensor
    compressed_lens: Dict[int, torch.Tensor]
    topk_total_by_ratio: Dict[int, torch.Tensor]
    compressed_offset: int = 128
    is_cuda_graph: bool = False
    pool_block_tables: Dict[str, torch.Tensor] = field(default_factory=dict)
    pool_write_slot_mappings: Dict[str, torch.Tensor] = field(default_factory=dict)
    swa_abs_idx: torch.Tensor = field(default=None)  # type: ignore[assignment]
    active_token_mask: Optional[torch.Tensor] = None

    def tensor_ptrs(self) -> Dict[str, int]:
        return _collect_tensor_ptrs(
            (
                ("start_pos", self.start_pos),
                ("slot_mapping_swa", self.slot_mapping_swa),
                ("topk_window_idxs", self.topk_window_idxs),
                ("topk_buffer_compressed", self.topk_buffer_compressed),
                ("swa_abs_idx", self.swa_abs_idx),
                ("active_token_mask", self.active_token_mask),
            ),
            (
                ("slot_mapping_compressed", self.slot_mapping_compressed),
                ("compressed_lens", self.compressed_lens),
                ("topk_total_by_ratio", self.topk_total_by_ratio),
                ("pool_block_tables", self.pool_block_tables),
                ("pool_write_slot_mappings", self.pool_write_slot_mappings),
            ),
        )


def _step_pos(sp: torch.Tensor, q_len: int, dev: torch.device) -> torch.Tensor:
    q = torch.arange(q_len, device=dev, dtype=torch.int32).view(1, q_len)
    return sp.to(device=dev, dtype=torch.int32).view(-1, 1) + q


def build_swa_slots(p2d: torch.Tensor, win: int, stride: int) -> torch.Tensor:
    base = torch.arange(int(p2d.shape[0]), device=p2d.device, dtype=torch.int32)
    return (base.view(-1, 1) * stride + (p2d % win)).reshape(-1)


def build_cmp_slots(p2d: torch.Tensor, ratio: int, stride: int) -> torch.Tensor:
    ap1 = p2d + 1
    base = torch.arange(int(p2d.shape[0]), device=p2d.device, dtype=torch.int32)
    slots = (base.view(-1, 1) * stride + ap1 // ratio - 1).reshape(-1)
    return torch.where(((ap1 % ratio) == 0).reshape(-1), slots, -1)


def build_win_topk_idxs(p2d: torch.Tensor, win: int) -> torch.Tensor:
    kr = torch.arange(win, device=p2d.device, dtype=torch.int32).view(1, 1, win)
    ab = p2d.unsqueeze(-1)
    ring = ((p2d % win).unsqueeze(-1) + 1 + kr) % win
    return torch.where(ab >= (win - 1), ring, torch.where(kr <= ab, kr, -1))


def build_dense_cmp_idxs(clens: torch.Tensor, q_len: int, k: int) -> torch.Tensor:
    ar = torch.arange(k, device=clens.device, dtype=torch.int32).view(1, 1, k)
    d = ar.expand(int(clens.shape[0]), q_len, k)
    return torch.where(d < clens.view(-1, 1, 1), d, -1)


def build_swa_abs_idx(p2d: torch.Tensor, win: int) -> torch.Tensor:
    wr = torch.arange(win, device=p2d.device, dtype=torch.int32).view(1, 1, win)
    cand = (p2d.unsqueeze(-1) - win + 1).clamp(min=0) + wr
    return torch.where(cand <= p2d.unsqueeze(-1), cand, -1)


def copy_paged_block_tables(
    pbt: Dict[str, torch.Tensor], src_bt: Dict[str, torch.Tensor], bs: int
) -> None:
    for at, src in src_bt.items():
        if at not in pbt:
            continue
        dst = pbt[at]
        if (
            dst.data_ptr() == src.data_ptr()
            and dst.shape[0] <= src.shape[0]
            and dst.shape[1] == src.shape[1]
            and dst.stride() == src.stride()
        ):
            continue
        nr, nc = min(src.shape[0], dst.shape[0]), min(src.shape[1], dst.shape[1])
        cap = dst.is_cuda and torch.cuda.is_current_stream_capturing()
        if not cap and bs < dst.shape[0]:
            dst[bs:].zero_()
        dst[:nr, :nc].copy_(src[:nr, :nc])
        if not cap and nc < dst.shape[1]:
            dst[:nr, nc:].zero_()


def compute_paged_write_slots(
    btm: Dict[str, torch.Tensor],
    epb: Dict[str, int],
    p2d: torch.Tensor,
    win: int,
    has_r: Callable[[int], bool],
    bs: int,
    tpb_m: Optional[Dict[str, int]] = None,
    dom_fn: Optional[Callable[[str, int], int]] = None,
) -> Dict[str, torch.Tensor]:
    from rtp_llm.models_py.modules.dsv4.fp8.decode.pool_slot_mapping import (
        compute_kv_pool_slot_mapping,
    )

    out: Dict[str, torch.Tensor] = {}
    if _kv.SWA_KV in btm:
        E = epb[_kv.SWA_KV] if _kv.SWA_KV in epb else win
        tpb = tpb_m[_kv.SWA_KV] if tpb_m is not None else E
        out[_kv.SWA_KV] = compute_kv_pool_slot_mapping(
            btm[_kv.SWA_KV][:bs], p2d.reshape(-1), E, tpb, E
        )
    ap1 = p2d + 1
    for rk, writers in ((4, (_kv.CSA_KV, _kv.INDEXER_KV)), (128, (_kv.HCA_KV,))):
        if not has_r(rk):
            continue
        cs = torch.where((ap1 % rk) == 0, ap1 // rk - 1, -1).reshape(-1)
        for at in writers:
            if at in btm:
                E = epb[at] if at in epb else 1
                raw = tpb_m[at] if tpb_m is not None else E
                tpb = (
                    dom_fn(at, raw)
                    if (tpb_m is not None and dom_fn is not None)
                    else raw
                )
                out[at] = compute_kv_pool_slot_mapping(btm[at][:bs], cs, E, tpb, E)
    return out


def _collect_tensor_ptrs(
    tensors: Tuple[Tuple[str, Any], ...],
    dicts: Tuple[Tuple[str, Dict[Any, Any]], ...],
) -> Dict[str, int]:
    snap: Dict[str, int] = {}
    for k, v in tensors:
        if type(v) is torch.Tensor:
            snap[k] = v.data_ptr()
    for k, d in dicts:
        if type(d) is dict:
            for r, t in d.items():
                if type(t) is torch.Tensor:
                    snap[f"{k}[{r}]"] = t.data_ptr()
    return snap


def _snapshot_ptrs(m: Any) -> Dict[str, int]:
    return m.tensor_ptrs()


def _verify_no_realloc(m: Any, snap: Optional[Dict[str, int]]) -> None:
    if snap is not None:
        cur = _snapshot_ptrs(m)
        for k, pb in snap.items():
            assert (
                cur[k] == pb
            ), f"forbid_realloc violated on '{k}': {hex(pb)} != {hex(cur[k])}"


def _alloc_common_kw(
    B: int,
    ql: int,
    win: int,
    hd: int,
    msl: int,
    ratios: List[int],
    ik: int,
    dev: torch.device,
    is_cg: bool,
    wr_fn: Callable[[int, int, int], int],
) -> Dict[str, Any]:
    T, i32 = B * ql, torch.int32
    sc, cl, st, tt = {}, {}, {}, {}
    for r in sorted({r for r in ratios if r > 1}):
        s = msl // r
        st[r] = s
        sc[r] = torch.full((T,), -1, dtype=i32, device=dev)
        cl[r] = torch.zeros(B, dtype=i32, device=dev)
        tt[r] = torch.full((B, ql, win + wr_fn(r, s, ik)), -1, dtype=i32, device=dev)
    return {
        "batch_size": B,
        "q_len_per_req": ql,
        "total_tokens": T,
        "window_size": win,
        "head_dim": hd,
        "swa_buffer_t_dim": win,
        "compressed_buffer_t_dim_per_ratio": st,
        "start_pos": torch.zeros(B, dtype=i32, device=dev),
        "slot_mapping_swa": torch.full((T,), -1, dtype=i32, device=dev),
        "slot_mapping_compressed": sc,
        "topk_window_idxs": torch.full((B, ql, win), -1, dtype=i32, device=dev),
        "topk_buffer_compressed": torch.full((B, ql, ik), -1, dtype=i32, device=dev),
        "compressed_lens": cl,
        "topk_total_by_ratio": tt,
        "compressed_offset": win,
        "is_cuda_graph": is_cg,
        "swa_abs_idx": torch.full((B, ql, win), -1, dtype=i32, device=dev),
    }


def _alloc_paged_dicts(
    B: int,
    T: int,
    mbs: Dict[str, int],
    dev: torch.device,
    dtypes: Optional[Dict[str, torch.dtype]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    pbt = {
        a: torch.zeros(B, mb, dtype=(dtypes[a] if dtypes else torch.int32), device=dev)
        for a, mb in mbs.items()
    }
    psl = {
        a: torch.full((T,), 0 if a == _kv.SWA_KV else -1, dtype=torch.int64, device=dev)
        for a in mbs
    }
    return pbt, psl


def _update_common_cpu(
    m: Any, sp: torch.Tensor, bs: int, *, per_token_dense: bool = False
) -> torch.Tensor:
    ql, win, dev, T = m.q_len_per_req, m.window_size, sp.device, bs * m.q_len_per_req
    p2d = _step_pos(sp, ql, dev)
    wi = build_win_topk_idxs(p2d, win)
    m.start_pos[:bs].copy_(p2d[:, 0])
    m.slot_mapping_swa[:T].copy_(build_swa_slots(p2d, win, win))
    m.topk_window_idxs[:bs].copy_(wi)
    m.topk_buffer_compressed[:bs].fill_(-1)
    if m.swa_abs_idx is not None:
        m.swa_abs_idx[:bs].copy_(build_swa_abs_idx(p2d, win))
    for r, st in m.slot_mapping_compressed.items():
        st[:T].copy_(build_cmp_slots(p2d, r, m.compressed_buffer_t_dim_per_ratio[r]))
        clt = ((p2d + 1) // r).to(torch.int32)
        m.compressed_lens[r][:bs].copy_(clt[:, -1])
        tot = m.topk_total_by_ratio[r]
        tot[:bs, :, :win].copy_(wi)
        if r == 4:
            tot[:bs, :, win:].fill_(-1)
        elif per_token_dense:
            wr = int(tot.shape[-1]) - win
            d = (
                torch.arange(wr, device=dev, dtype=torch.int32)
                .view(1, 1, wr)
                .expand(bs, ql, wr)
            )
            tot[:bs, :, win:].copy_(torch.where(d < clt.view(bs, ql, 1), d, -1))
        else:
            tot[:bs, :, win:].copy_(
                build_dense_cmp_idxs(m.compressed_lens[r][:bs], ql, tot.shape[-1] - win)
            )
    return p2d


def _alloc_meta(
    B: int,
    ql: int,
    win: int,
    hd: int,
    msl: int,
    ratios: List[int],
    ik: int,
    dev: torch.device,
    is_cg: bool,
    mbs: Optional[Dict[str, int]] = None,
    dts: Optional[Dict[str, torch.dtype]] = None,
) -> DSv4DecodeAttnMetadata:
    kw = _alloc_common_kw(
        B, ql, win, hd, msl, ratios, ik, dev, is_cg, lambda _r, _s, k: k
    )
    if mbs:
        kw["pool_block_tables"], kw["pool_write_slot_mappings"] = _alloc_paged_dicts(
            B, B * ql, mbs, dev, dts
        )
    return DSv4DecodeAttnMetadata(**kw)


def allocate_decode_metadata(
    max_batch_size: int,
    q_len: int,
    window_size: int,
    head_dim: int,
    max_seq_len: int,
    compress_ratios: List[int],
    index_topk: int,
    device: torch.device,
    paged_pool_specs: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> DSv4DecodeAttnMetadata:
    mbs = {t: s[2] for t, s in paged_pool_specs.items()} if paged_pool_specs else None
    return _alloc_meta(
        max_batch_size,
        q_len,
        window_size,
        head_dim,
        max_seq_len,
        compress_ratios,
        index_topk,
        device,
        True,
        mbs,
    )


def update_decode_metadata_in_place(
    meta: DSv4DecodeAttnMetadata,
    start_pos: torch.Tensor,
    forbid_realloc: bool = False,
    paged_block_tables: Optional[Dict[str, torch.Tensor]] = None,
    paged_pool_entries_per_block: Optional[Dict[str, int]] = None,
) -> None:
    bs, ql, win = int(start_pos.shape[0]), meta.q_len_per_req, meta.window_size
    snap = _snapshot_ptrs(meta) if forbid_realloc else None
    p2d = _update_common_cpu(meta, start_pos, bs)
    if paged_block_tables is not None and paged_pool_entries_per_block is not None:
        copy_paged_block_tables(meta.pool_block_tables, paged_block_tables, bs)
        slots = compute_paged_write_slots(
            meta.pool_block_tables,
            paged_pool_entries_per_block,
            p2d,
            win,
            lambda rk: rk in meta.slot_mapping_compressed,
            bs,
        )
        for at, m in slots.items():
            meta.pool_write_slot_mappings[at][: bs * ql].copy_(m)
    meta.batch_size, meta.total_tokens = bs, bs * ql
    _verify_no_realloc(meta, snap)


def build_decode_metadata(
    start_pos: torch.Tensor,
    q_len: int,
    window_size: int,
    head_dim: int,
    max_seq_len: int,
    compress_ratios: List[int],
    index_topk: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    paged_block_tables: Optional[Dict[str, torch.Tensor]] = None,
    paged_pool_entries_per_block: Optional[Dict[str, int]] = None,
) -> DSv4DecodeAttnMetadata:
    del dtype
    has_p = bool(paged_block_tables and paged_pool_entries_per_block)
    mbs = {a: int(bt.shape[1]) for a, bt in paged_block_tables.items()} if has_p else None  # type: ignore[union-attr]
    dts = {a: bt.dtype for a, bt in paged_block_tables.items()} if has_p else None  # type: ignore[union-attr]
    m = _alloc_meta(
        int(start_pos.shape[0]),
        q_len,
        window_size,
        head_dim,
        max_seq_len,
        compress_ratios,
        index_topk,
        device,
        False,
        mbs,
        dts,
    )
    update_decode_metadata_in_place(
        m,
        start_pos,
        paged_block_tables=paged_block_tables,
        paged_pool_entries_per_block=paged_pool_entries_per_block,
    )
    return m
