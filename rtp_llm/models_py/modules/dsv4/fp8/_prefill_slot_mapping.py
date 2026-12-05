"""Low-level DSV4 FP8 prefill metadata types, tensor adapters, and slot mappers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4.cp import CPContext
from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import (  # noqa: F401
    is_cuda_stream_capturing,
)
from rtp_llm.models_py.modules.dsv4.fp8._pool_reader import CompressedKPoolReader
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace

_DSV4_FP8_KV_ENTRY_BYTES = 584
_DSV4_FP8_INDEXER_ENTRY_BYTES = 132
BIND_KEEP = object()


def _flat_1d(t: torch.Tensor) -> torch.Tensor:
    return t if t.dim() == 1 and t.is_contiguous() else t.reshape(-1).contiguous()


def _flat_opt(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if t is None else _flat_1d(t)


def _to_dt(t: torch.Tensor, dev: Any, dt: Any, contig: bool = False) -> torch.Tensor:
    out = t if (t.device == dev and t.dtype == dt) else t.to(device=dev, dtype=dt)
    return out if (not contig or out.is_contiguous()) else out.contiguous()


def _cp_vec(t: Optional[torch.Tensor], fallback: int, dev: Any) -> torch.Tensor:
    src = t if t is not None else torch.tensor([int(fallback)], device=dev)
    return _to_dt(src, dev, torch.long).reshape(-1)


def _excl_cumsum_i32(x: torch.Tensor, dev: Any) -> torch.Tensor:
    out = torch.zeros((int(x.numel()),), dtype=torch.int32, device=dev)
    if x.numel() > 1:
        out[1:] = torch.cumsum(_to_dt(x[:-1], dev, torch.int32), dim=0)
    return out


_POOL_FILL_KEYS = (
    "out k_cache seq_lens gather_lens block_table "
    "block_size offset cu_dst_offsets max_tokens_hint"
).split()


def _pool_fill_args(ws_buf, k_cache, seq_lens, gl, bt, eb, off, cu, hint):
    return dict(
        zip(_POOL_FILL_KEYS, (ws_buf, k_cache, seq_lens, gl, bt, eb, off, cu, hint))
    )


def _build_suffix_pool_slot_mapping(
    *,
    block_table,
    seq_lens,
    gather_lens,
    entries_per_block,
    tokens_per_block_for_block_table,
    ring_entries,
    max_gather=None,
) -> torch.Tensor:
    epb = int(entries_per_block)
    tpb, re = int(tokens_per_block_for_block_table), int(ring_entries)
    assert epb > 0 and tpb > 0 and re > 0 and gather_lens.numel() == seq_lens.numel()
    bt, sl, gl, ints = block_table, seq_lens, gather_lens, (torch.int32, torch.int64)
    if sl.numel() > 0 and all(t.is_cuda and t.dtype in ints for t in (bt, sl, gl)):
        mg = int(gl.max().item()) if max_gather is None else int(max_gather)
        if mg <= 0:
            return torch.empty((int(sl.numel()), 0), dtype=torch.long, device=bt.device)
        from rtp_llm.models_py.modules.dsv4.fp8 import _swa_ops_triton as _swa_ops

        return _swa_ops.compute_suffix_pool_slot_mapping(
            bt,
            sl,
            gl,
            entries_per_block=epb,
            tokens_per_block_for_block_table=tpb,
            ring_entries=re,
            max_gather=mg,
        )
    dev, B = bt.device, int(sl.numel())
    if B == 0:
        return torch.empty((0, 0), dtype=torch.long, device=dev)
    g = _to_dt(gl, dev, torch.long).reshape(-1)
    mg = (
        int(g.max().item())
        if (max_gather is None and g.numel())
        else int(max_gather or 0)
    )
    if mg <= 0:
        return torch.empty((B, 0), dtype=torch.long, device=dev)
    if int(bt.shape[1]) <= 0:
        return torch.full((B, mg), -1, dtype=torch.long, device=dev)
    s = _to_dt(sl, dev, torch.long).reshape(-1)
    step = torch.arange(mg, device=dev, dtype=torch.long)
    apos = (s - g)[:, None] + step[None]
    bsq = apos // tpb
    inc = (step[None] < g[:, None]) & (apos >= 0) & (bsq < int(bt.shape[1]))
    req = torch.arange(B, device=dev, dtype=torch.long)[:, None]
    bid = _to_dt(bt[:B], dev, torch.long)[req, torch.where(inc, bsq, 0)]
    return torch.where(inc & (bid > 0), bid * epb + (apos % re), -1).contiguous()


@contextmanager
def bind_attn_cache(attn, kv_cache=None, block_tables_by_type=None, cp_ctx=BIND_KEEP):
    """Temporarily bind KV cache, block tables, and optional CP context onto ``attn``."""
    prev_kv, prev_bt, prev_cp = (
        attn._kv_cache,
        attn._block_tables_by_type,
        attn._cp_ctx,
    )
    if kv_cache is not None:
        attn._kv_cache = kv_cache
    if block_tables_by_type is not None:
        attn._block_tables_by_type = block_tables_by_type
    if cp_ctx is not BIND_KEEP:
        attn._cp_ctx = cp_ctx
    try:
        yield attn
    finally:
        attn._kv_cache = prev_kv
        attn._block_tables_by_type = prev_bt
        attn._cp_ctx = prev_cp


class SwaPrefillMeta(NamedTuple):
    slot_mapping: Optional[torch.Tensor] = None
    query_start_loc: Optional[torch.Tensor] = None
    combined_seq_lens: Optional[torch.Tensor] = None
    topk_length_kv_full: Optional[torch.Tensor] = None
    combined_gather_lens: Optional[torch.Tensor] = None
    combined_gather_len_max: int = 0
    M: int = 0
    cache_seq_lens: Optional[torch.Tensor] = None
    cache_gather_lens: Optional[torch.Tensor] = None
    prefix_len_max: int = 0
    combined_indices: Optional[torch.Tensor] = None
    combined_lens: Optional[torch.Tensor] = None
    slot_in_flat: Optional[torch.Tensor] = None
    cache_slot_mapping: Optional[torch.Tensor] = None
    slot_compaction: Optional[CPByteSlicedSlotCompaction] = None
    cache_compaction: Optional[CPByteSlicedSlotCompaction] = None
    cache_cu_tiles: Optional[torch.Tensor] = None
    cache_total_tiles: Optional[int] = None
    total_ws_rows: int = 0
    cu_swa_offsets: Optional[torch.Tensor] = None
    cu_swa_offsets_cpu: Optional[Tuple[int, ...]] = None


class WorkspaceMeta(NamedTuple):
    M: int
    N: int
    swa_eb: int
    cmp_eb: int
    swa_bt_int32: torch.Tensor
    cmp_bt_int32: torch.Tensor
    swa_seq_lens: torch.Tensor
    cmp_seq_lens: torch.Tensor
    swa_gather_lens: torch.Tensor
    swa_cache_seq_lens: torch.Tensor
    swa_cache_gather_lens: torch.Tensor
    qsl: torch.Tensor
    dense_cmp_topk: Optional[torch.Tensor]
    new_k_slot_in_flat: torch.Tensor
    cmp_reader: Optional[CompressedKPoolReader] = None
    use_cp_raw_q_merge: bool = False
    swa_cache_slot_mapping: Optional[torch.Tensor] = None
    swa_cache_compaction: Optional[CPByteSlicedSlotCompaction] = None
    hca_combine_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None
    cmp_cu_tiles: Optional[torch.Tensor] = None
    cmp_total_tiles: Optional[int] = None
    swa_cache_cu_tiles: Optional[torch.Tensor] = None
    swa_cache_total_tiles: Optional[int] = None
    total_ws_rows: int = 0
    cu_cmp_offsets: Optional[torch.Tensor] = None
    cu_swa_offsets: Optional[torch.Tensor] = None
    cu_swa_offsets_cpu: Optional[Tuple[int, ...]] = None


class CsaPrefillMeta(NamedTuple):
    indexer_meta: Any
    compressor_meta: Any
    workspace_meta: Optional[WorkspaceMeta]


class HcaPrefillMeta(NamedTuple):
    compressor_meta: Any
    workspace_meta: Optional[WorkspaceMeta]


class PrefillMeta(NamedTuple):
    seqlen: int
    seqlen_full: int
    rd: int
    device: torch.device
    cp_ctx: Optional[CPContext]
    cp_on: bool
    freqs_cis: torch.Tensor
    topk_idxs: torch.Tensor
    sp_int: int
    any_cont: bool
    row_seqlens_full: torch.Tensor
    use_varlen: bool = False
    sp_per_req: Optional[torch.Tensor] = None
    cu_seqlens: Optional[torch.Tensor] = None
    batch_size: int = 1
    input_lengths: Optional[torch.Tensor] = None
    prefix_lengths: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None
    req_id_per_token: Optional[torch.Tensor] = None
    max_seqlen_q: int = 0
    swa_meta: Optional[SwaPrefillMeta] = None
    csa_meta: Optional[CsaPrefillMeta] = None
    hca_meta: Optional[HcaPrefillMeta] = None
    workspace: Optional["PrefillWorkspace"] = None
    freqs_cis_source_id: int = 0


class PrefillQKV(NamedTuple):
    qr: Optional[torch.Tensor]
    q: Optional[torch.Tensor]
    kv_full: Optional[torch.Tensor]
    qr_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    kv_local: Optional[torch.Tensor] = None


@dataclass
class _RaggedPlan:
    N: int = 0
    gather_len_max: int = 0
    total_cmp_tokens: Optional[int] = None
    total_ws_rows: int = 0
    cu_cmp: Optional[torch.Tensor] = None
    cu_swa: Optional[torch.Tensor] = None
    cu_swa_cpu: Optional[Tuple[int, ...]] = None
    cmp_cu_tiles: Optional[torch.Tensor] = None
    cmp_total_tiles: Optional[int] = None
    swa_cu_tiles: Optional[torch.Tensor] = None
    swa_total_tiles: Optional[int] = None

    def ws_tail(self) -> tuple:
        return (
            self.cmp_cu_tiles,
            self.cmp_total_tiles,
            self.swa_cu_tiles,
            self.swa_total_tiles,
            self.total_ws_rows,
            self.cu_cmp,
            self.cu_swa,
            self.cu_swa_cpu,
        )


def _build_pool_spec(hd: int, ihd: int) -> Dict[str, tuple]:
    kv_spec = (torch.uint8, _DSV4_FP8_KV_ENTRY_BYTES)
    spec = dict.fromkeys((_kv.SWA_KV, _kv.CSA_KV, _kv.HCA_KV), kv_spec)
    spec[_kv.INDEXER_KV] = (torch.uint8, _DSV4_FP8_INDEXER_ENTRY_BYTES)
    spec[_kv.CSA_STATE] = (torch.float32, 4 * hd)
    spec[_kv.HCA_STATE] = (torch.float32, 2 * hd)
    spec[_kv.INDEXER_STATE] = (torch.float32, 4 * ihd)
    return spec


def _view_key(t: torch.Tensor) -> tuple:
    return (t.dtype, t.device, t.shape, t.stride(), t.storage_offset(), t.data_ptr())


def _same_storage_view(a: torch.Tensor, b: Optional[torch.Tensor]) -> bool:
    return b is not None and _view_key(a) == _view_key(b)


def _flatten_varlen(seqlen, B, cu, inp, pf, pos, req, sp=None):
    raw = [cu, inp, pf, pos, req] + ([sp] if sp is not None else [])
    nms = "cu_seqlens input_lengths prefix_lengths position_ids req_id_per_token sp_per_req"
    flat = [_flat_1d(t) for t in raw]
    for n, t, e in zip(nms.split(), flat, (B + 1, B, B, seqlen, seqlen, B)):
        assert t.numel() == e, f"{n} expected {e}, got {t.shape}"
    return tuple(flat) if sp is not None else (*flat, None)
