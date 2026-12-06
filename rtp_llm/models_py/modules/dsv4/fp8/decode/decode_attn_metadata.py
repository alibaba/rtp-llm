"""Per-step decode attention metadata for DeepSeek-V4 (FP8 / FlashMLA)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4.decode import decode_attn_metadata as _dm
from rtp_llm.models_py.modules.dsv4.fp8.decode._fused_prepare_meta_triton import (
    fused_phase2b_pool_slot_mapping,
    fused_update_decode_meta_pure,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.paged_topk_translator import (
    build_req_id_per_token,
    translate_local_to_global_slots,
)


@dataclass
class DSv4DecodeAttnMetadataFP8:
    """Metadata produced once per FP8 decode step, consumed by every layer."""

    batch_size: int
    q_len_per_req: int
    total_tokens: int
    window_size: int
    head_dim: int
    max_seq_len: int
    swa_buffer_t_dim: int
    compressed_buffer_t_dim_per_ratio: Dict[int, int]
    start_pos: torch.Tensor
    position_ids: torch.Tensor
    position_ids_long: torch.Tensor
    slot_mapping_swa: torch.Tensor
    slot_mapping_compressed: Dict[int, torch.Tensor]
    topk_window_idxs: torch.Tensor
    topk_buffer_compressed: torch.Tensor
    compressed_lens: Dict[int, torch.Tensor]
    compressed_lens_per_token: Dict[int, torch.Tensor]
    topk_total_by_ratio: Dict[int, torch.Tensor]
    compressed_offset: int = 128
    is_cuda_graph: bool = False
    pool_block_tables: Dict[str, torch.Tensor] = field(default_factory=dict)
    paged_pool_tokens_per_block: Dict[str, int] = field(default_factory=dict)
    pool_write_slot_mappings: Dict[str, torch.Tensor] = field(default_factory=dict)
    compressor_state_slot_mappings: Dict[str, torch.Tensor] = field(
        default_factory=dict
    )
    swa_abs_idx: torch.Tensor = field(default=None)  # type: ignore[assignment]
    req_id_per_token: Optional[torch.Tensor] = None
    req_id_per_token_long: Optional[torch.Tensor] = None
    decode_seq_start_per_req: Optional[torch.Tensor] = None
    decode_cu_seq_per_req: Optional[torch.Tensor] = None
    swa_global_slots: Optional[torch.Tensor] = None
    hca_cmp_global_slots: Optional[torch.Tensor] = None
    sched_meta_cache: Dict[Tuple[int, Optional[str]], Any] = field(default_factory=dict)
    swa_topk_length: Optional[torch.Tensor] = None
    compressed_topk_length_by_ratio: Dict[int, torch.Tensor] = field(
        default_factory=dict
    )
    hca_front_position_ids_16: Optional[torch.Tensor] = None
    hca_front_state_rows_16: Optional[torch.Tensor] = None
    _sched_meta_capturing: bool = False
    active_token_mask: Optional[torch.Tensor] = None
    rope_freqs_by_source: Dict[int, torch.Tensor] = field(default_factory=dict)

    def tensor_ptrs(self) -> Dict[str, int]:
        return _dm._collect_tensor_ptrs(
            (
                ("start_pos", self.start_pos),
                ("position_ids", self.position_ids),
                ("position_ids_long", self.position_ids_long),
                ("slot_mapping_swa", self.slot_mapping_swa),
                ("topk_window_idxs", self.topk_window_idxs),
                ("topk_buffer_compressed", self.topk_buffer_compressed),
                ("swa_abs_idx", self.swa_abs_idx),
                ("req_id_per_token", self.req_id_per_token),
                ("req_id_per_token_long", self.req_id_per_token_long),
                ("decode_seq_start_per_req", self.decode_seq_start_per_req),
                ("decode_cu_seq_per_req", self.decode_cu_seq_per_req),
                ("swa_global_slots", self.swa_global_slots),
                ("hca_cmp_global_slots", self.hca_cmp_global_slots),
                ("swa_topk_length", self.swa_topk_length),
                ("hca_front_position_ids_16", self.hca_front_position_ids_16),
                ("hca_front_state_rows_16", self.hca_front_state_rows_16),
                ("active_token_mask", self.active_token_mask),
            ),
            (
                ("slot_mapping_compressed", self.slot_mapping_compressed),
                ("compressed_lens", self.compressed_lens),
                ("compressed_lens_per_token", self.compressed_lens_per_token),
                ("topk_total_by_ratio", self.topk_total_by_ratio),
                ("pool_block_tables", self.pool_block_tables),
                ("pool_write_slot_mappings", self.pool_write_slot_mappings),
                (
                    "compressor_state_slot_mappings",
                    self.compressor_state_slot_mappings,
                ),
                (
                    "compressed_topk_length_by_ratio",
                    self.compressed_topk_length_by_ratio,
                ),
                ("rope_freqs_by_source", self.rope_freqs_by_source),
            ),
        )


def get_or_build_sched_meta(
    metadata: DSv4DecodeAttnMetadataFP8,
    *,
    batch_size: int,
    q_len: int,
    num_heads: int,
    topk: int,
    extra_attn_type: Optional[str] = None,
) -> Any:
    from rtp_llm.models_py.utils.flash_mla_legacy import (
        get_mla_metadata,  # type: ignore[import-not-found]
    )

    try:
        cap = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    except Exception:
        cap = False
    if cap and not metadata._sched_meta_capturing:
        metadata.sched_meta_cache.clear()
    metadata._sched_meta_capturing = cap
    key = (batch_size, extra_attn_type)
    sm = metadata.sched_meta_cache[key] if key in metadata.sched_meta_cache else None
    if sm is None:
        sm, _ = get_mla_metadata(
            None,
            batch_size * q_len * num_heads,
            topk,
            num_heads,
            1,
            is_fp8_kvcache=True,
        )
        metadata.sched_meta_cache[key] = sm
    return sm


def _parse_paged_pool_specs(specs: Optional[Dict[str, Tuple[int, int, int]]]) -> tuple:
    epb, tpb, mb = {}, {}, {}
    for tag, spec in (specs or {}).items():
        vals = tuple(int(v) for v in spec)
        if len(vals) != 3 or any(v <= 0 for v in vals):
            raise ValueError(f"bad paged_pool_specs for {tag}: {spec!r}")
        epb[str(tag)], tpb[str(tag)], mb[str(tag)] = vals
    return epb, tpb, mb


def _resolve_paged_pool_tokens_per_block(
    epb: Dict[str, int], tpb: Optional[Dict[str, int]]
) -> Dict[str, int]:
    if tpb is None:
        raise ValueError("paged_pool_tokens_per_block is required for paged pools")
    out: Dict[str, int] = {}
    for tag in epb:
        if tag not in tpb or int(tpb[tag]) <= 0:
            raise ValueError(f"invalid paged_pool_tokens_per_block for tag={tag}")
        out[str(tag)] = int(tpb[tag])
    return out


def _compressed_domain_tokens_per_block(tag: str, raw_tpb: int) -> int:
    r = 4 if tag in (_kv.CSA_KV, _kv.INDEXER_KV) else (128 if tag == _kv.HCA_KV else 1)
    if r > 1 and int(raw_tpb) % r != 0:
        raise ValueError(f"tokens_per_block({raw_tpb}) % ratio({r}) != 0 for {tag}")
    return int(raw_tpb) // r


def _compute_state_pool_slot_mapping(
    bt: torch.Tensor, pos: torch.Tensor, req: torch.Tensor, epb: int, tpb: int
) -> torch.Tensor:
    if pos.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=pos.device)
    p64, bt64 = pos.to(torch.long), bt.to(torch.long)
    bid = bt64[req.to(torch.long), (p64 // tpb) % int(bt64.shape[1])]
    return torch.where(bid > 0, bid * epb + (p64 % epb), -1)


def _build_position_ids_2d(
    sp: torch.Tensor, q_len: int, dev: torch.device
) -> torch.Tensor:
    return _dm._step_pos(sp, q_len, dev)


def _read_attn_pos_source(attn: Any, q_len: int) -> Tuple[bool, bool, bool, Any]:
    """Read (is_target_verify, is_prefill, use_prefix, dev_src) from attention inputs."""
    try:
        tv = bool(attn.is_target_verify)
    except AttributeError:
        tv = False
    try:
        pf = bool(attn.is_prefill)
    except AttributeError:
        pf = False
    up = tv or (pf and q_len > 1)
    try:
        ds = attn.prefix_lengths_device if up else attn.sequence_lengths_plus_1_device
    except AttributeError:
        ds = None
    return tv, pf, up, ds


def _build_start_pos_from_attention_inputs(
    attn: Any, dev: torch.device, max_seq_len: int, q_len: int
) -> torch.Tensor:
    if type(attn) is torch.Tensor:
        sp = attn
    else:
        _, _, up, ds = _read_attn_pos_source(attn, q_len)
        if dev.type == "cuda" and ds is not None and ds.is_cuda and ds.numel() > 0:
            sp = ds if up else ds - 1
        else:
            sp = attn.prefix_lengths if up else attn.sequence_lengths
    hi = max(0, int(max_seq_len) - int(q_len))
    return torch.clamp(sp.to(device=dev, dtype=torch.int32), min=0, max=hi)


def _cmp_width(r: int, s: int, ik: int) -> int:
    return int(ik) if int(r) == 4 else ((int(s) + 63) // 64) * 64


def _pad16_tail(t: Optional[torch.Tensor], T: int, fill: int) -> None:
    if (
        t is not None
        and T < 16
        and not (t.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        t[T:16].fill_(fill)


def _update_topk_lengths_in_place(
    m: DSv4DecodeAttnMetadataFP8, sp: torch.Tensor, bs: int, full_width: bool = False
) -> None:
    ql, win = int(m.q_len_per_req), int(m.window_size)
    if m.swa_topk_length is not None:
        v = (sp.to(torch.int32) + ql).clamp_(min=0, max=win)
        (
            m.swa_topk_length[:bs].fill_(win)
            if full_width
            else m.swa_topk_length[:bs].copy_(v)
        )
    for r, out in m.compressed_topk_length_by_ratio.items():
        tt = m.topk_total_by_ratio[r] if r in m.topk_total_by_ratio else None
        wr = int(tt.shape[-1]) - win if tt is not None else None
        if full_width and wr is not None:
            out[:bs].fill_(wr)
        elif not full_width and r in m.compressed_lens:
            cl = m.compressed_lens[r]
            out[:bs].copy_(cl[:bs].clamp(max=wr) if wr is not None else cl[:bs])


def _translate_global(
    m: DSv4DecodeAttnMetadataFP8,
    epb: Dict[str, int],
    tpb: Dict[str, int],
    bs: int,
    T: int,
) -> None:
    if m.req_id_per_token is None:
        return
    bts, rb, win = m.pool_block_tables, m.req_id_per_token[:T], m.window_size
    sgs, hgs, sai = m.swa_global_slots, m.hca_cmp_global_slots, m.swa_abs_idx
    if _kv.SWA_KV in bts and sgs is not None and sai is not None:
        args = (rb, bts[_kv.SWA_KV][:bs], sai[:bs].reshape(T, win))
        translate_local_to_global_slots(
            *args, epb[_kv.SWA_KV], tpb[_kv.SWA_KV], out=sgs[:T]
        )
    if _kv.HCA_KV in bts and hgs is not None and 128 in m.topk_total_by_ratio:
        ht = m.topk_total_by_ratio[128]
        hl = ht[:bs, :, win:].reshape(T, ht.shape[-1] - win)
        ct = _compressed_domain_tokens_per_block(_kv.HCA_KV, tpb[_kv.HCA_KV])
        translate_local_to_global_slots(
            rb, bts[_kv.HCA_KV][:bs], hl, epb[_kv.HCA_KV], ct, out=hgs[:T]
        )


def _bind_16(t: torch.Tensor, fill: int) -> Tuple[torch.Tensor, torch.Tensor]:
    n = int(t.numel())
    if n >= 16:
        return t, t[:16]
    b = torch.full((16,), fill, dtype=t.dtype, device=t.device)
    if n > 0:
        b[:n].copy_(t)
    return b[:n], b


def _alloc_fp8_meta(
    B: int,
    ql: int,
    win: int,
    hd: int,
    msl: int,
    ratios: List[int],
    ik: int,
    dev: torch.device,
    pspecs: Optional[Dict[str, Tuple[int, int, int]]] = None,
    *,
    is_cuda_graph: bool = True,
    has_paged: bool = True,
    pbt_dtypes: Optional[Dict[str, torch.dtype]] = None,
) -> DSv4DecodeAttnMetadataFP8:
    T, i32 = B * ql, torch.int32
    kw = _dm._alloc_common_kw(
        B, ql, win, hd, msl, ratios, ik, dev, is_cuda_graph, _cmp_width
    )
    st = kw["compressed_buffer_t_dim_per_ratio"]
    pl, hp16 = _bind_16(torch.zeros(T, dtype=torch.long, device=dev), 0)
    clt = {r: torch.zeros((B, ql), dtype=i32, device=dev) for r in st}
    ct = {r: torch.zeros(B, dtype=i32, device=dev) for r in st}
    kw.update(
        {
            "max_seq_len": msl,
            "position_ids": torch.zeros(T, dtype=i32, device=dev),
            "position_ids_long": pl,
            "compressed_lens_per_token": clt,
            "swa_topk_length": torch.zeros(B, dtype=i32, device=dev),
            "hca_front_position_ids_16": hp16,
            "compressed_topk_length_by_ratio": ct,
        }
    )
    if has_paged:
        _, tres, pmb = _parse_paged_pool_specs(pspecs)
        pbt, psl = _dm._alloc_paged_dicts(B, T, pmb, dev, pbt_dtypes)
        sslots, hs16 = {}, None
        for at in (_kv.CSA_STATE, _kv.HCA_STATE, _kv.INDEXER_STATE):
            if at in pmb:
                raw = torch.full((T,), -1, dtype=torch.int64, device=dev)
                sslots[at], hs16 = (
                    _bind_16(raw, -1) if at == _kv.HCA_STATE else (raw, hs16)
                )
        rid = build_req_id_per_token(B, ql, dev)
        hg_w = _cmp_width(128, st[128] if 128 in st else ik, ik)
        kw.update(
            {
                "pool_block_tables": pbt,
                "paged_pool_tokens_per_block": tres,
                "pool_write_slot_mappings": psl,
                "compressor_state_slot_mappings": sslots,
                "req_id_per_token": rid,
                "req_id_per_token_long": rid.to(torch.long),
                "decode_seq_start_per_req": torch.zeros(
                    B, dtype=torch.int64, device=dev
                ),
                "decode_cu_seq_per_req": torch.arange(
                    0, (B + 1) * ql, ql, dtype=torch.int64, device=dev
                ),
                "swa_global_slots": torch.full((T, win), -1, dtype=i32, device=dev),
                "hca_cmp_global_slots": torch.full(
                    (T, hg_w), -1, dtype=i32, device=dev
                ),
                "hca_front_state_rows_16": hs16,
            }
        )
    return DSv4DecodeAttnMetadataFP8(**kw)


def allocate_decode_metadata_fp8(
    max_batch_size: int,
    q_len: int,
    window_size: int,
    head_dim: int,
    max_seq_len: int,
    compress_ratios: List[int],
    index_topk: int,
    device: torch.device,
    paged_pool_specs: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> DSv4DecodeAttnMetadataFP8:
    a = (max_batch_size, q_len, window_size, head_dim, max_seq_len)
    b = (compress_ratios, index_topk, device, paged_pool_specs)
    return _alloc_fp8_meta(*a, *b)


def _fill_meta_cpu(
    m: DSv4DecodeAttnMetadataFP8, sp: torch.Tensor, bs: int, full_width: bool
) -> None:
    T = bs * m.q_len_per_req
    p2d = _dm._update_common_cpu(m, sp, bs, per_token_dense=True)
    pf = p2d.reshape(-1).contiguous()
    m.position_ids[:T].copy_(pf)
    if m.position_ids_long is not None:
        m.position_ids_long[:T].copy_(pf.to(torch.long))
        _pad16_tail(m.hca_front_position_ids_16, T, 0)
    if m.decode_seq_start_per_req is not None:
        m.decode_seq_start_per_req[:bs].copy_(sp)
    for r, clt in m.compressed_lens_per_token.items():
        clt[:bs].copy_(((p2d + 1) // r).to(torch.int32))
    _update_topk_lengths_in_place(m, sp, bs, full_width=full_width)


def _update_compressor_state_slot_mappings(
    meta: DSv4DecodeAttnMetadataFP8,
    bs: int,
    epb: Dict[str, int],
    tpb: Optional[Dict[str, int]] = None,
) -> None:
    st_map, T = meta.compressor_state_slot_mappings, bs * meta.q_len_per_req
    tres = tpb or meta.paged_pool_tokens_per_block
    if (
        st_map
        and meta.position_ids_long is not None
        and meta.req_id_per_token_long is not None
    ):
        pos, req = meta.position_ids_long[:T], meta.req_id_per_token_long[:T]
        for at, out in st_map.items():
            if at in meta.pool_block_tables and tres is not None:
                m = _compute_state_pool_slot_mapping(
                    meta.pool_block_tables[at][:bs], pos, req, epb[at], tres[at]
                )
                out[:T].copy_(m)
    _pad16_tail(meta.hca_front_state_rows_16, T, -1)


def update_decode_metadata_in_place_fp8(
    meta: DSv4DecodeAttnMetadataFP8,
    attention_inputs: Any,
    *,
    forbid_realloc: bool = False,
    paged_block_tables: Optional[Dict[str, torch.Tensor]] = None,
    paged_pool_entries_per_block: Optional[Dict[str, int]] = None,
    paged_pool_tokens_per_block: Optional[Dict[str, int]] = None,
    capture_full_width_lengths: bool = False,
) -> None:
    ql, dev = meta.q_len_per_req, meta.start_pos.device
    sp = _build_start_pos_from_attention_inputs(
        attention_inputs, dev, meta.max_seq_len, ql
    )
    bs, T = int(sp.shape[0]), int(sp.shape[0]) * ql
    if paged_pool_entries_per_block and paged_pool_tokens_per_block is None:
        raise ValueError("paged_pool_tokens_per_block is required for paged pools")
    snap = _dm._snapshot_ptrs(meta) if forbid_realloc else None
    if sp.is_cuda:
        fused_update_decode_meta_pure(
            meta,
            sp,
            meta.max_seq_len,
            update_extra_fields=True,
            update_topk_lengths=not capture_full_width_lengths,
        )
        if capture_full_width_lengths:
            _update_topk_lengths_in_place(meta, sp, bs, full_width=True)
    else:
        _fill_meta_cpu(meta, sp, bs, capture_full_width_lengths)
    if paged_block_tables and paged_pool_entries_per_block:
        tres = _resolve_paged_pool_tokens_per_block(
            paged_pool_entries_per_block,
            paged_pool_tokens_per_block or meta.paged_pool_tokens_per_block,
        )
        meta.paged_pool_tokens_per_block = dict(tres)
        _dm.copy_paged_block_tables(meta.pool_block_tables, paged_block_tables, bs)
        st_map = meta.compressor_state_slot_mappings
        if sp.is_cuda:
            bts = meta.pool_block_tables
            use_fused = bool(st_map and all(bts[a].is_cuda for a in st_map if a in bts))
            pargs = (meta, sp, bs, paged_pool_entries_per_block, tres)
            fused_phase2b_pool_slot_mapping(*pargs, update_state_slots=use_fused)
        else:
            use_fused, epb = False, paged_pool_entries_per_block
            c0 = (
                meta.pool_block_tables,
                epb,
                _dm._step_pos(sp, ql, dev),
                meta.window_size,
            )
            c1 = (
                lambda r: r in meta.slot_mapping_compressed,
                bs,
                tres,
                _compressed_domain_tokens_per_block,
            )
            for at, m in _dm.compute_paged_write_slots(*c0, *c1).items():
                meta.pool_write_slot_mappings[at][:T].copy_(m)
        if not use_fused:
            _update_compressor_state_slot_mappings(
                meta, bs, paged_pool_entries_per_block, tres
            )
        _translate_global(meta, paged_pool_entries_per_block, tres, bs, T)
    meta.batch_size, meta.total_tokens = bs, T
    _dm._verify_no_realloc(meta, snap)


def build_decode_metadata_fp8(
    attention_inputs: Any,
    q_len: int,
    window_size: int,
    head_dim: int,
    max_seq_len: int,
    compress_ratios: List[int],
    index_topk: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
    paged_block_tables: Optional[Dict[str, torch.Tensor]] = None,
    paged_pool_entries_per_block: Optional[Dict[str, int]] = None,
    paged_pool_tokens_per_block: Optional[Dict[str, int]] = None,
) -> DSv4DecodeAttnMetadataFP8:
    del dtype
    sp = _build_start_pos_from_attention_inputs(
        attention_inputs, device, max_seq_len, q_len
    )
    has_p = bool(paged_block_tables and paged_pool_entries_per_block)
    pspecs = pbt_dt = tres = None
    if has_p:
        assert (
            paged_block_tables is not None and paged_pool_entries_per_block is not None
        )
        tres = _resolve_paged_pool_tokens_per_block(
            paged_pool_entries_per_block, paged_pool_tokens_per_block
        )
        pspecs = {
            a: (paged_pool_entries_per_block[a], tres[a], int(bt.shape[1]))
            for a, bt in paged_block_tables.items()
        }
        pbt_dt = {a: bt.dtype for a, bt in paged_block_tables.items()}
    a = (int(sp.shape[0]), q_len, window_size, head_dim, max_seq_len)
    b = (compress_ratios, index_topk, device, pspecs)
    m = _alloc_fp8_meta(*a, *b, is_cuda_graph=False, has_paged=has_p, pbt_dtypes=pbt_dt)
    ukw = {
        "paged_block_tables": paged_block_tables,
        "paged_pool_entries_per_block": paged_pool_entries_per_block,
        "paged_pool_tokens_per_block": tres,
    }
    update_decode_metadata_in_place_fp8(m, sp, **ukw)
    return m
