# -*- coding: utf-8 -*-
"""Host LRU prefix checkpointing and block-boundary split forward for Qwen3.8 reuse_cache."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CAPTURE_AUX_HIDDEN, INPUT_CU_SEQLENS,
    INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_MROPE_POSITIONS, INPUT_POSITIONS, INPUT_Q_LENS,
    INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL,
)
from rtp_llm.tpu.worker.modules.base.multimodal import (
    decode_mm_extra_input, decode_mm_features, parse_mrope_positions, parse_text_tokens_mask, slice_multimodal_inputs,
)
from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, pd_wire, spmd_mesh

from . import pools_store
from .batch_types import _np

INPUT_REQUEST_ID = "request_id"

__all__ = [
    "BoundarySplitPlan", "INPUT_REQUEST_ID", "PrefixCheckpoint", "Qwen38PrefixCkptStore",
    "execute_boundary_split_forward", "has_block_boundary_crossing", "invalidate_overwritten_blocks",
    "maybe_restore_prefix_checkpoints", "maybe_save_step_checkpoints", "plan_boundary_split_forward",
    "plan_sequence_chunks", "restore_slot_checkpoint", "run_boundary_split_forward",
    "snapshot_slot_checkpoint", "sync_before_snapshot_or_restore",
]


@dataclass(frozen=True)
class PrefixCheckpoint:
    """Detached host snapshot of all per-request recurrent and boundary states at a block edge."""

    gdn_conv: Dict[int, Any]
    gdn_recurrent: Dict[int, Any]
    ple_conv: Dict[int, Any]
    ple_history: Tuple[int, ...]
    qsa_ring: Dict[int, Any]
    open_blk_pos0: Any
    mrope_delta: int
    has_mrope_delta: bool

    def clone(self) -> "PrefixCheckpoint":
        np = _np()
        return PrefixCheckpoint(
            gdn_conv={int(k): np.array(v, copy=True) for k, v in self.gdn_conv.items()},
            gdn_recurrent={int(k): np.array(v, copy=True) for k, v in self.gdn_recurrent.items()},
            ple_conv={int(k): np.array(v, copy=True) for k, v in self.ple_conv.items()},
            ple_history=tuple(int(t) for t in self.ple_history),
            qsa_ring={int(k): np.array(v, copy=True) for k, v in self.qsa_ring.items()},
            open_blk_pos0=np.array(self.open_blk_pos0, dtype=np.int32, copy=True),
            mrope_delta=int(self.mrope_delta),
            has_mrope_delta=bool(self.has_mrope_delta),
        )


class Qwen38PrefixCkptStore:
    """Host-side LRU prefix checkpoint store keyed by ``tuple(block_ids)``."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: "OrderedDict[Tuple[int, ...], PrefixCheckpoint]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def save(self, block_prefix: Sequence[int], ckpt: PrefixCheckpoint) -> None:
        key = tuple(int(b) for b in block_prefix)
        if not key:
            return
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = ckpt.clone()
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def lookup(self, block_prefix: Sequence[int]) -> Optional[PrefixCheckpoint]:
        key = tuple(int(b) for b in block_prefix)
        if not key or (hit := self._entries.get(key)) is None:
            return None
        self._entries.move_to_end(key)
        return hit.clone()

    def lookup_prefix(self, block_table: Sequence[int], seq_len: int, page_size: int) -> Optional[PrefixCheckpoint]:
        ps, sl = int(page_size), int(seq_len)
        if sl <= 0 or ps <= 0 or (sl % ps) != 0:
            return None
        n_blk = sl // ps
        return self.lookup(block_table[:n_blk]) if len(block_table) >= n_blk else None

    def invalidate_blocks(self, blocks: Sequence[int]) -> int:
        if not blocks or not self._entries:
            return 0
        dirty = {int(b) for b in blocks}
        stale = [key for key in self._entries if any(b in dirty for b in key)]
        for key in stale:
            self._entries.pop(key, None)
        return len(stale)


def plan_sequence_chunks(seq_len: int, q_len: int, page_size: int) -> List[Tuple[int, int, int, int]]:
    """Split ``q_len`` into ``(tok_s, tok_e, kv_s, kv_e)`` aligned at block boundaries."""
    s, q, ps = int(seq_len), int(q_len), int(page_size)
    if q <= 0 or ps <= 0:
        return [(0, q, s, s + q)] if q > 0 else []
    end_kv = s + q
    boundaries = list(range((s // ps + 1) * ps, end_kv, ps))
    if not boundaries:
        return [(0, q, s, end_kv)]
    chunks: List[Tuple[int, int, int, int]] = []
    cur_kv = s
    for b in boundaries:
        chunks.append((cur_kv - s, b - s, cur_kv, b))
        cur_kv = b
    chunks.append((cur_kv - s, q, cur_kv, end_kv))
    return chunks


def has_block_boundary_crossing(
    seq_lens: Sequence[int], cu_q: Sequence[int], page_size: int, *, mode: Optional[str] = None
) -> bool:
    ps = int(page_size)
    if ps <= 0 or mode == MODE_DECODE:
        return False
    for i, s in enumerate(seq_lens):
        qi = int(cu_q[i + 1]) - int(cu_q[i]) if i + 1 < len(cu_q) else 0
        if qi > 1 and (int(s) // ps + 1) * ps < int(s) + qi:
            return True
    return False


def invalidate_overwritten_blocks(
    ckpt_store: Optional[Qwen38PrefixCkptStore], seq_lens: Sequence[int], cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]], page_size: int, *, q_lens: Optional[Sequence[int]] = None,
) -> int:
    ps = int(page_size)
    if ckpt_store is None or ps <= 0 or len(ckpt_store) == 0:
        return 0
    written: Set[int] = set()
    for i, s in enumerate(seq_lens):
        kv_s = int(s)
        q = int(q_lens[i]) if (q_lens is not None and i < len(q_lens)) else (int(cu_q[i + 1]) - int(cu_q[i]) if i + 1 < len(cu_q) else 0)
        if q <= 0 or i >= len(block_tables):
            continue
        bt = block_tables[i]
        for blk_idx in range(kv_s // ps, min((kv_s + q - 1) // ps + 1, len(bt))):
            written.add(int(bt[blk_idx]))
    return ckpt_store.invalidate_blocks(list(written)) if written else 0


def _slot_device_of(store: Any, fallback: Optional[Callable[[int], Any]]) -> Callable[[int], Any]:
    def _dev(li: int) -> Any:
        for tbl in (store.gdn_conv, store.gdn_recurrent, store.ple_conv, store.ring):
            if (arr := tbl.get(li)) is not None and (d := pd_wire.arr_device(arr)) is not None:
                return d
        return fallback(li) if fallback is not None else None
    return _dev


def sync_before_snapshot_or_restore(owner: Any) -> None:
    if owner is None:
        return
    if owner._prefill_spmd is not None:
        owner._prefill_spmd.join_pending_commit()
    if owner._decode_rs is not None and owner._decode_rs._stacked is not None:
        owner._decode_rs.adopt_to_store()


def snapshot_slot_checkpoint(owner: Any, slot: int) -> PrefixCheckpoint:
    sync_before_snapshot_or_restore(owner)
    sl = int(slot)
    snap = owner._store.snapshot_slot(sl)
    hist = tuple(int(t) for t in (owner._ple_history.get(sl) or ()))
    return PrefixCheckpoint(
        gdn_conv=snap["gdn_conv"], gdn_recurrent=snap["gdn_recurrent"], ple_conv=snap["ple_conv"],
        ple_history=hist, qsa_ring=snap["qsa_ring"], open_blk_pos0=snap["open_blk_pos0"],
        mrope_delta=int(snap["mrope_delta"]), has_mrope_delta=bool(snap["has_mrope_delta"]),
    )


def restore_slot_checkpoint(owner: Any, slot: int, ckpt: PrefixCheckpoint) -> None:
    sync_before_snapshot_or_restore(owner)
    if owner._decode_rs is not None and owner._decode_rs._stacked is not None:
        owner._decode_rs.disengage()
    sl, store = int(slot), owner._store
    fallback_dev = None if owner._seg_weights is None else owner._seg_weights.device_of
    store.restore_slot(
        sl,
        {
            "gdn_conv": ckpt.gdn_conv, "gdn_recurrent": ckpt.gdn_recurrent, "ple_conv": ckpt.ple_conv,
            "qsa_ring": ckpt.qsa_ring, "open_blk_pos0": ckpt.open_blk_pos0,
            "mrope_delta": ckpt.mrope_delta, "has_mrope_delta": ckpt.has_mrope_delta,
        },
        device_of=_slot_device_of(store, fallback_dev),
    )
    if ckpt.ple_history:
        owner._ple_history[sl] = [int(t) for t in ckpt.ple_history]
    else:
        owner._ple_history.pop(sl, None)
    if owner.pools is not None:
        pools_store.sync_device_pools(owner.pools, store)


def maybe_restore_prefix_checkpoints(
    ckpt_store: Optional[Qwen38PrefixCkptStore], owner: Any, batch: Any, slots: Optional[Sequence[int]],
    fresh_zero: Set[int], preimp: Set[int], page_size: int, *, allow_untagged: bool = False,
) -> int:
    if ckpt_store is None or len(ckpt_store) == 0 or int(page_size) <= 0 or not slots:
        return 0
    restored = 0
    for s, sl_raw in enumerate(slots):
        sl, kv_s = int(sl_raw), int(batch.seq_lens[s])
        if kv_s <= 0 or sl in preimp or (sl not in fresh_zero and not allow_untagged):
            continue
        if (ckpt := ckpt_store.lookup_prefix(batch.block_tables[s], kv_s, int(page_size))) is None:
            continue
        restore_slot_checkpoint(owner, sl, ckpt)
        fresh_zero.discard(sl)
        preimp.add(sl)
        restored += 1
    return restored


def maybe_save_step_checkpoints(
    ckpt_store: Optional[Qwen38PrefixCkptStore], owner: Any, batch: Any, slots: Sequence[int], page_size: int,
) -> int:
    ps = int(page_size)
    if ckpt_store is None or ps <= 0:
        return 0
    invalidate_overwritten_blocks(ckpt_store, batch.seq_lens, batch.cu_q, batch.block_tables, ps, q_lens=batch.q_lens)
    saved = 0
    for s, sl_raw in enumerate(slots):
        if s >= len(batch.seq_lens) or s >= len(batch.q_lens) or s >= len(batch.block_tables):
            continue
        kv_after = int(batch.seq_lens[s]) + int(batch.q_lens[s])
        if kv_after <= 0 or (kv_after % ps) != 0:
            continue
        n_blk, bt = kv_after // ps, batch.block_tables[s]
        if len(bt) >= n_blk:
            ckpt_store.save(bt[:n_blk], snapshot_slot_checkpoint(owner, int(sl_raw)))
            saved += 1
    return saved


@dataclass(frozen=True)
class BoundarySplitPlan:
    """Validated host plan for block-boundary-split prefill execution."""
    mode: str
    seq_lens: Tuple[int, ...]
    cu_q: Tuple[int, ...]
    block_tables: Tuple[Tuple[int, ...], ...]
    q_lens: Optional[Tuple[int, ...]]
    capture_aux: bool
    last_only: bool
    steps: Tuple[Tuple[bool, Dict[str, Any]], ...]


def plan_boundary_split_forward(runner: Any, inputs: Mapping[str, Any], mode: str) -> BoundarySplitPlan:
    """Validate host inputs and plan per-chunk ``sub_inputs`` without device execution."""
    page_size, num_blocks = int(runner.kv_page_tokens), int(runner.kv_num_blocks)
    batch_meta.validate_forward_batch(inputs, (batch_meta.PoolGeometry(page_size, num_blocks),), error=ValueError)
    token_ids, seq_lens = [int(t) for t in inputs[INPUT_TOKEN_IDS]], [int(s) for s in inputs[INPUT_SEQ_LENS]]
    cu_q, block_tables = [int(c) for c in inputs[INPUT_CU_SEQLENS]], [[int(b) for b in row] for row in inputs[INPUT_BLOCK_TABLES]]
    total_tokens, raw_pos, positions_all = int(cu_q[-1]), inputs.get(INPUT_POSITIONS), None
    if raw_pos is not None:
        pos_list = [int(p) for p in raw_pos]
        if len(pos_list) == total_tokens:
            positions_all = pos_list
        elif len(pos_list) != 3 * total_tokens:
            raise ValueError(f"positions length {len(pos_list)} != total_tokens={total_tokens}")
    mrope_all = parse_mrope_positions(inputs, total_tokens)
    decode_mm_features(inputs)
    parse_text_tokens_mask(inputs, total_tokens)
    decode_mm_extra_input(inputs)
    raw_pc = inputs.get("prefill_chunk")
    if raw_pc not in (None, 0, False, "", "0") and (type(raw_pc) is not int or raw_pc < 1):
        raise ValueError(f"prefill_chunk must be positive int, got {raw_pc!r}")
    capture_aux = bool(inputs.get(INPUT_CAPTURE_AUX_HIDDEN))
    last_only, rids = bool(inputs.get(INPUT_LAST_TOKEN_ONLY)) and not capture_aux, batch_meta.explicit_row_request_ids(inputs)
    raw_single_rid, raw_q_lens = inputs.get(INPUT_REQUEST_ID), inputs.get(INPUT_Q_LENS)
    raw_cbt = inputs.get(INPUT_CACHE_BLOCK_TABLES)
    q_lens_norm = tuple(int(q) for q in raw_q_lens) if raw_q_lens is not None else None
    steps: List[Tuple[bool, Dict[str, Any]]] = []
    for i, seq_len in enumerate(seq_lens):
        s_start, s_end = int(cu_q[i]), int(cu_q[i + 1])
        if not (chunks := plan_sequence_chunks(seq_len, s_end - s_start, page_size)):
            continue
        bt_row, row_rid = block_tables[i], rids[i]
        if row_rid is None and raw_single_rid is not None:
            row_rid = (raw_single_rid[i] if i < len(raw_single_rid) else None) if type(raw_single_rid) in (list, tuple) else (raw_single_rid if len(seq_lens) == 1 else None)
        row_cbt: Optional[Dict[str, Any]] = None
        if type(raw_cbt) is dict and raw_cbt:
            per_row = {tag_k: [rows_v[i]] for tag_k, rows_v in raw_cbt.items() if type(rows_v) in (list, tuple) and i < len(rows_v)}
            if per_row:
                row_cbt = per_row
        for ci, (loc_s, loc_e, kv_s, _kv_e) in enumerate(chunks):
            g_s, g_e = s_start + loc_s, s_start + loc_e
            sub_q = g_e - g_s
            sub_inputs: Dict[str, Any] = {
                INPUT_TOKEN_IDS: token_ids[g_s:g_e], INPUT_SEQ_LENS: [kv_s], INPUT_CU_SEQLENS: [0, sub_q],
                INPUT_Q_LENS: [sub_q], INPUT_BLOCK_TABLES: [bt_row], INPUT_MODE: MODE_PREFILL,
            }
            if positions_all is not None:
                sub_inputs[INPUT_POSITIONS] = positions_all[g_s:g_e]
            if rids[i] is not None:
                sub_inputs[batch_meta.INPUT_REQUEST_IDS] = [rids[i]]
            if row_rid is not None:
                sub_inputs[INPUT_REQUEST_ID] = row_rid
            if row_cbt is not None:
                sub_inputs[INPUT_CACHE_BLOCK_TABLES] = row_cbt
            if capture_aux:
                sub_inputs[INPUT_CAPTURE_AUX_HIDDEN] = True
            sub_inputs.update(slice_multimodal_inputs(inputs, g_s, g_e, total_tokens=total_tokens))
            if mrope_all is not None and INPUT_MROPE_POSITIONS not in sub_inputs:
                sub_inputs[INPUT_MROPE_POSITIONS] = mrope_all[:, g_s:g_e].tolist()
            steps.append(((not last_only) or (ci == len(chunks) - 1), sub_inputs))
    return BoundarySplitPlan(
        mode=str(mode), seq_lens=tuple(seq_lens), cu_q=tuple(cu_q),
        block_tables=tuple(tuple(row) for row in block_tables), q_lens=q_lens_norm,
        capture_aux=capture_aux, last_only=last_only, steps=tuple(steps),
    )


def execute_boundary_split_forward(runner: Any, plan: BoundarySplitPlan) -> Tuple[Any, Dict[str, Any]]:
    """Execute a pre-validated ``BoundarySplitPlan`` across chunked device forwards."""
    np = _np()
    invalidate_overwritten_blocks(
        runner.prefix_ckpt, plan.seq_lens, plan.cu_q, plan.block_tables, int(runner.kv_page_tokens), q_lens=plan.q_lens
    )
    sample_chunks, aux_chunks = [], []
    for emit, sub_inputs in plan.steps:
        sample, aux, _sub_meta = runner._dispatch_step(sub_inputs)
        s_np = spmd_mesh.to_host_np(None, sample)
        a_np = spmd_mesh.to_host_np(None, aux) if aux is not None else None
        if not emit:
            continue
        sample_chunks.append(s_np[-1:] if plan.last_only else s_np)
        if plan.capture_aux and a_np is not None:
            aux_chunks.append(a_np[-1:] if plan.last_only else a_np)
    hidden_sz = int(runner.qwen38_config.hidden_size)
    sample_out = (sample_chunks[0] if len(sample_chunks) == 1 else np.concatenate(sample_chunks, axis=0)) if sample_chunks else np.zeros((0, hidden_sz), dtype=np.float32)
    fut: Any = (
        async_chain.MultiTensorFuture(sample_out, aux_chunks[0] if len(aux_chunks) == 1 else np.concatenate(aux_chunks, axis=0))
        if (plan.capture_aux and aux_chunks)
        else async_chain.ensure_future(sample_out)
    )
    n_out = int(sample_out.shape[0])
    return fut, async_chain.make_forward_meta(n_out, n_out, hidden_sz, mode=str(plan.mode), num_seqs=len(plan.seq_lens), bucket=None)


def run_boundary_split_forward(runner: Any, inputs: Mapping[str, Any], mode: str) -> Tuple[Any, Dict[str, Any]]:
    """Split boundary-crossing prefill at ``page_size`` boundaries so full blocks checkpoint cleanly."""
    return execute_boundary_split_forward(runner, plan_boundary_split_forward(runner, inputs, mode))
