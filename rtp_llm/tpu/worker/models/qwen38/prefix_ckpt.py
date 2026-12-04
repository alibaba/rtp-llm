# -*- coding: utf-8 -*-
"""Host LRU prefix checkpointing and block-boundary split forward for Qwen3.8 reuse_cache."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
import threading
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CAPTURE_AUX_HIDDEN, INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_MROPE_POSITIONS, INPUT_POSITIONS,
    INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL,
)
from rtp_llm.tpu.worker.modules.base.multimodal import (
    decode_mm_extra_input, decode_mm_features, parse_mrope_positions, parse_text_tokens_mask, slice_multimodal_inputs,
)
from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, pd_wire, spmd_mesh

from . import pools_store
from .batch_types import _np

INPUT_REQUEST_ID = "request_id"

__all__ = [
    "AsyncPrefixTapSpec", "AsyncTapCommitFuture", "AsyncTapPayload", "BoundarySplitPlan",
    "INPUT_REQUEST_ID", "PrefixCheckpoint", "Qwen38PrefixCkptStore",
    "enqueue_async_tap_save", "execute_boundary_split_forward", "has_block_boundary_crossing",
    "invalidate_overwritten_blocks", "maybe_restore_partial_prefix_checkpoints", "maybe_restore_prefix_checkpoints",
    "maybe_save_step_checkpoints",
    "plan_boundary_split_forward", "plan_sequence_chunks", "restore_slot_checkpoint",
    "run_boundary_split_forward", "should_split_at_page_boundary",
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


@dataclass(frozen=True)
class AsyncPrefixTapSpec:
    """Configuration for 4096-chunk in-device prefix tap checkpointing."""

    enabled: bool
    page_size: int = 128
    stride_pages: int = 8
    chunk_size_gdn: int = 64

    @property
    def tap_token_stride(self) -> int:
        return max(1, int(self.page_size)) * max(1, int(self.stride_pages))

    @property
    def gdn_tap_step(self) -> int:
        return max(1, self.tap_token_stride // max(1, int(self.chunk_size_gdn)))


class AsyncTapPayload(NamedTuple):
    """Device tap buffers emitted inside 4096-chunk forward for async D2H."""

    gdn_h_taps: Any
    gdn_conv_taps: Any
    ple_conv_taps: Any
    qsa_ring_taps: Any
    tap_kv_lens: Any


class AsyncTapCommitFuture:
    """Background commit handle joined via ``join_pending_commit()`` or ``result()``."""

    def __init__(self, fut: "Future[Tuple[Tuple[int, ...], ...]]") -> None:
        self._fut = fut

    def done(self) -> bool:
        return self._fut.done()

    def result(self, timeout: Optional[float] = None) -> Tuple[Tuple[int, ...], ...]:
        return self._fut.result(timeout=timeout)

    def join_pending_commit(self, timeout: Optional[float] = None) -> Tuple[Tuple[int, ...], ...]:
        return self._fut.result(timeout=timeout)


def _disk_key_digest(key: Tuple[int, ...]) -> str:
    payload = ",".join(str(int(b)) for b in key).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _write_ckpt_npz(path: str, key: Tuple[int, ...], ckpt: PrefixCheckpoint) -> None:
    np = _np()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {
        "key": [int(b) for b in key],
        "gdn_conv": sorted(int(k) for k in ckpt.gdn_conv),
        "gdn_recurrent": sorted(int(k) for k in ckpt.gdn_recurrent),
        "ple_conv": sorted(int(k) for k in ckpt.ple_conv),
        "qsa_ring": sorted(int(k) for k in ckpt.qsa_ring),
        "ple_history": [int(t) for t in ckpt.ple_history],
        "mrope_delta": int(ckpt.mrope_delta),
        "has_mrope_delta": bool(ckpt.has_mrope_delta),
    }
    arrays: Dict[str, Any] = {
        "__meta__": np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8),
        "open_blk_pos0": np.asarray(ckpt.open_blk_pos0, dtype=np.int32),
    }
    for prefix, tbl in (
        ("gdn_conv", ckpt.gdn_conv),
        ("gdn_recurrent", ckpt.gdn_recurrent),
        ("ple_conv", ckpt.ple_conv),
        ("qsa_ring", ckpt.qsa_ring),
    ):
        for lyr, arr in tbl.items():
            arrays[f"{prefix}__{int(lyr)}"] = np.asarray(arr)
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
    with open(tmp_path, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_path, path)


def _read_ckpt_npz(path: str, expected_key: Tuple[int, ...]) -> Optional[PrefixCheckpoint]:
    np = _np()
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as zf:
        meta = json.loads(bytes(np.asarray(zf["__meta__"], dtype=np.uint8).tolist()).decode("utf-8"))
        if tuple(int(b) for b in meta["key"]) != expected_key:
            return None
        return PrefixCheckpoint(
            gdn_conv={int(l): np.array(zf[f"gdn_conv__{int(l)}"], copy=True) for l in meta["gdn_conv"]},
            gdn_recurrent={int(l): np.array(zf[f"gdn_recurrent__{int(l)}"], copy=True) for l in meta["gdn_recurrent"]},
            ple_conv={int(l): np.array(zf[f"ple_conv__{int(l)}"], copy=True) for l in meta["ple_conv"]},
            ple_history=tuple(int(t) for t in meta["ple_history"]),
            qsa_ring={int(l): np.array(zf[f"qsa_ring__{int(l)}"], copy=True) for l in meta["qsa_ring"]},
            open_blk_pos0=np.array(zf["open_blk_pos0"], dtype=np.int32, copy=True),
            mrope_delta=int(meta["mrope_delta"]),
            has_mrope_delta=bool(meta["has_mrope_delta"]),
        )


class Qwen38PrefixCkptStore:
    """Host-side LRU prefix checkpoint store keyed by ``tuple(block_ids)`` with optional disk backing."""

    def __init__(
        self,
        max_entries: int = 512,
        *,
        enable_memory_cache: bool = True,
        enable_disk_cache: bool = False,
        disk_cache_dir: Optional[str] = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries)) if enable_memory_cache else 0
        self._enable_memory_cache = bool(enable_memory_cache)
        self._disk_cache_dir = str(disk_cache_dir) if disk_cache_dir else None
        self._enable_disk_cache = bool(enable_disk_cache and self._disk_cache_dir)
        self._entries: "OrderedDict[Tuple[int, ...], PrefixCheckpoint]" = OrderedDict()
        self._disk_index: Dict[Tuple[int, ...], str] = {}
        self._lock = threading.RLock()
        self._pending: List[AsyncTapCommitFuture] = []
        self._executor: Optional[ThreadPoolExecutor] = None

    def _submit_async(self, fn: Callable[[], Tuple[Tuple[int, ...], ...]]) -> AsyncTapCommitFuture:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="q38-pfx-tap")
            fut = AsyncTapCommitFuture(self._executor.submit(fn))
            self._pending.append(fut)
            return fut

    def join_pending_commit(self, timeout: Optional[float] = None) -> int:
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        for fut in pending:
            fut.result(timeout=timeout)
        return len(pending)

    def __len__(self) -> int:
        self.join_pending_commit()
        with self._lock:
            if not self._disk_index:
                return len(self._entries)
            return len(set(self._entries) | set(self._disk_index))

    def clear(self) -> None:
        self.join_pending_commit()
        with self._lock:
            self._entries.clear()
            disk_paths = list(self._disk_index.values())
            self._disk_index.clear()
            executor = self._executor
            self._executor = None
        for path in disk_paths:
            if os.path.exists(path):
                os.remove(path)
        if executor is not None:
            executor.shutdown(wait=True)

    def _disk_path_for(self, key: Tuple[int, ...]) -> str:
        assert self._disk_cache_dir is not None
        return os.path.join(self._disk_cache_dir, f"pfx_{_disk_key_digest(key)}.npz")

    def save(self, block_prefix: Sequence[int], ckpt: PrefixCheckpoint, *, _owned: bool = False) -> None:
        key = tuple(int(b) for b in block_prefix)
        if not key:
            return
        cloned = ckpt if _owned else ckpt.clone()
        disk_path: Optional[str] = None
        with self._lock:
            if self._enable_memory_cache and self._max_entries > 0:
                if key in self._entries:
                    self._entries.move_to_end(key)
                self._entries[key] = cloned
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
            if self._enable_disk_cache:
                disk_path = self._disk_path_for(key)
                self._disk_index[key] = disk_path
        if disk_path is not None:
            _write_ckpt_npz(disk_path, key, cloned)

    def lookup(self, block_prefix: Sequence[int]) -> Optional[PrefixCheckpoint]:
        self.join_pending_commit()
        key = tuple(int(b) for b in block_prefix)
        if not key:
            return None
        with self._lock:
            if (hit := (self._entries[key] if key in self._entries else None)) is not None:
                self._entries.move_to_end(key)
                return hit.clone()
            disk_path = (self._disk_index[key] if key in self._disk_index else None) if self._enable_disk_cache else None
            if disk_path is None and self._enable_disk_cache:
                disk_path = self._disk_path_for(key)
        if disk_path is None:
            return None
        loaded = _read_ckpt_npz(disk_path, key)
        if loaded is None:
            return None
        with self._lock:
            self._disk_index[key] = disk_path
            if self._enable_memory_cache and self._max_entries > 0:
                self._entries[key] = loaded.clone()
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
        return loaded

    def lookup_prefix(self, block_table: Sequence[int], seq_len: int, page_size: int) -> Optional[PrefixCheckpoint]:
        ps, sl = int(page_size), int(seq_len)
        if sl <= 0 or ps <= 0 or (sl % ps) != 0:
            return None
        n_blk = sl // ps
        return self.lookup(block_table[:n_blk]) if len(block_table) >= n_blk else None

    def invalidate_blocks(self, blocks: Sequence[int]) -> int:
        self.join_pending_commit()
        if not blocks:
            return 0
        dirty = {int(b) for b in blocks}
        removed_paths: List[str] = []
        with self._lock:
            stale_mem = [key for key in self._entries if any(b in dirty for b in key)]
            stale_disk = [key for key in self._disk_index if any(b in dirty for b in key)]
            stale_all = set(stale_mem) | set(stale_disk)
            for key in stale_mem:
                self._entries.pop(key, None)
            for key in stale_disk:
                if (path := self._disk_index.pop(key, None)) is not None:
                    removed_paths.append(path)
        for path in removed_paths:
            if os.path.exists(path):
                os.remove(path)
        return len(stale_all)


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
            if li in tbl and (arr := tbl[li]) is not None and (d := pd_wire.arr_device(arr)) is not None:
                return d
        return fallback(li) if fallback is not None else None
    return _dev


def _parse_bool_opt(raw: Any) -> Optional[bool]:
    if raw is None:
        return None
    if type(raw) is bool:
        return raw
    if type(raw) is int:
        return raw != 0
    if type(raw) is str:
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off", ""):
            return False
    return bool(raw)


def _runner_spmd_prefill_active(runner: Any) -> bool:
    r_dir = dir(runner)
    if "_spmd_cfg" in r_dir and runner._spmd_cfg is not None:
        sc = runner._spmd_cfg
        sc_dir = dir(sc)
        active = bool(sc.spmd_prefill_active) if "spmd_prefill_active" in sc_dir else False
        is_dec = bool(sc.is_pd_decode) if "is_pd_decode" in sc_dir else False
        return active and not is_dec
    if "spmd_prefill_active" in r_dir:
        return bool(runner.spmd_prefill_active)
    return "_prefill_spmd" in r_dir and runner._prefill_spmd is not None


def should_split_at_page_boundary(runner: Any, inputs: Mapping[str, Any], mode: str) -> bool:
    """Return False when spmd_prefill_active + async tap/chunked mode (avoids 128-tok micro-splitting)."""
    if str(mode) != MODE_PREFILL or runner is None:
        return False
    if INPUT_IS_TARGET_VERIFY in inputs and bool(inputs[INPUT_IS_TARGET_VERIFY]):
        return False
    r_dir = dir(runner)
    if "_spmd_cfg" in r_dir and runner._spmd_cfg is not None and bool(runner._spmd_cfg.is_pd_decode):
        return False
    if "_plan_ready" in r_dir and not bool(runner._plan_ready):
        return False
    if "reuse_cache" in r_dir and not bool(runner.reuse_cache):
        return False
    pt = int(runner.kv_page_tokens) if ("kv_page_tokens" in r_dir and runner.kv_page_tokens is not None) else 0
    if pt <= 0 or INPUT_SEQ_LENS not in inputs or INPUT_CU_SEQLENS not in inputs:
        return False
    if not has_block_boundary_crossing(inputs[INPUT_SEQ_LENS], inputs[INPUT_CU_SEQLENS], pt, mode=str(mode)):
        return False
    if not _runner_spmd_prefill_active(runner):
        return True
    cfg_map = runner.config if ("config" in r_dir and type(runner.config) is dict) else None
    tap_explicit: Optional[bool] = None
    if "prefix_tap_spec" in r_dir and type(runner.prefix_tap_spec) is AsyncPrefixTapSpec:
        tap_explicit = bool(runner.prefix_tap_spec.enabled)
    elif cfg_map is not None:
        if "async_prefix_tap" in cfg_map:
            tap_explicit = _parse_bool_opt(cfg_map["async_prefix_tap"])
        elif "enable_async_prefix_tap" in cfg_map:
            tap_explicit = _parse_bool_opt(cfg_map["enable_async_prefix_tap"])
    stride_pages = 0
    if "prefix_tap_spec" in r_dir and type(runner.prefix_tap_spec) is AsyncPrefixTapSpec:
        stride_pages = int(runner.prefix_tap_spec.stride_pages)
    elif cfg_map is not None and "prefix_ckpt_stride_pages" in cfg_map and cfg_map["prefix_ckpt_stride_pages"] is not None:
        stride_pages = int(cfg_map["prefix_ckpt_stride_pages"])
    in_chunk = inputs["prefill_chunk"] if "prefill_chunk" in inputs else None
    cfg_chunk = (
        int(cfg_map["prefill_chunk"])
        if (cfg_map is not None and "prefill_chunk" in cfg_map and type(cfg_map["prefill_chunk"]) is int)
        else 0
    )
    feat_chunk = (
        int(runner.features.prefill_chunk)
        if ("features" in r_dir and runner.features is not None and "prefill_chunk" in dir(runner.features) and runner.features.prefill_chunk is not None)
        else 0
    )
    has_buckets = (
        "_spmd_cfg" in r_dir and runner._spmd_cfg is not None
        and "prefill_token_buckets" in dir(runner._spmd_cfg)
        and bool(runner._spmd_cfg.prefill_token_buckets)
    )
    chunked_mode = (
        stride_pages >= 2
        or (type(in_chunk) is int and in_chunk >= pt)
        or cfg_chunk >= pt
        or feat_chunk >= pt
        or has_buckets
    )
    if tap_explicit is False and not chunked_mode:
        return True
    if tap_explicit is True or chunked_mode:
        return False
    return False


def _is_empty_tap(arr: Any) -> bool:
    return arr is None or (type(arr) in (tuple, list) and len(arr) == 0)


def _collect_tap_device_leaves(arr: Any, out: List[Any], seen: Set[int]) -> None:
    np = _np()
    if _is_empty_tap(arr) or type(arr) is np.ndarray:
        return
    if type(arr) is dict:
        for v in arr.values():
            _collect_tap_device_leaves(v, out, seen)
        return
    aid = id(arr)
    if aid not in seen:
        seen.add(aid)
        out.append(arr)


def _materialize_tap_tree(arr: Any, host_map: Optional[Mapping[int, Any]] = None) -> Any:
    np = _np()
    if _is_empty_tap(arr):
        return None
    if type(arr) is dict:
        return {int(k): _materialize_tap_tree(v, host_map) for k, v in arr.items()}
    if type(arr) is np.ndarray:
        return arr
    if host_map is not None and id(arr) in host_map:
        return host_map[id(arr)]
    return spmd_mesh.to_host_np(None, arr)


def _extract_layer_tap_dict(
    taps_host: Any,
    tap_idx: int,
    layers: Optional[Sequence[int]],
    *,
    copy_slices: bool = True,
) -> Dict[int, Any]:
    np = _np()
    if _is_empty_tap(taps_host):
        return {}
    if type(taps_host) is dict:
        if copy_slices:
            return {int(lyr): np.array(arr[tap_idx], copy=True) for lyr, arr in taps_host.items()}
        return {int(lyr): np.asarray(arr[tap_idx]) for lyr, arr in taps_host.items()}
    n_lyrs = int(taps_host.shape[0])
    if n_lyrs == 0:
        return {}
    lyr_ids = tuple(int(l) for l in layers) if layers is not None else tuple(range(n_lyrs))
    if len(lyr_ids) != n_lyrs:
        raise ValueError(f"tap layer count {n_lyrs} != layer ids {len(lyr_ids)}")
    if copy_slices:
        return {lyr_ids[li]: np.array(taps_host[li, tap_idx], copy=True) for li in range(n_lyrs)}
    return {lyr_ids[li]: np.asarray(taps_host[li, tap_idx]) for li in range(n_lyrs)}


def _ple_history_at_kv(
    ple_tokens: Sequence[int],
    seq_len: int,
    q_len: int,
    kv_end: int,
    ple_keep: int,
    ple_history_prefix: Sequence[int],
) -> Tuple[int, ...]:
    keep = max(0, int(ple_keep))
    if keep == 0:
        return ()
    n_tok = len(ple_tokens)
    if n_tok >= seq_len + q_len and seq_len > 0:
        lo = max(0, kv_end - keep)
        return tuple(int(t) for t in ple_tokens[lo:kv_end])
    loc_end = max(0, min(n_tok, kv_end - seq_len))
    tail = [int(t) for t in ple_tokens[max(0, loc_end - keep) : loc_end]]
    if len(tail) < keep and ple_history_prefix:
        need = keep - len(tail)
        pref = [int(t) for t in ple_history_prefix[-need:]]
        return tuple(pref + tail)
    return tuple(tail)


def enqueue_async_tap_save(
    store: Qwen38PrefixCkptStore,
    block_table: Sequence[int],
    seq_len: int,
    q_len: int,
    tap_payload: AsyncTapPayload,
    ple_tokens: Tuple[int, ...],
    *,
    page_size: int,
    stride_pages: int = 1,
    gdn_layers: Optional[Sequence[int]] = None,
    ple_layers: Optional[Sequence[int]] = None,
    qsa_layers: Optional[Sequence[int]] = None,
    ple_keep: int = 2,
    ple_history_prefix: Sequence[int] = (),
    open_blk_pos0_by_tap: Optional[Sequence[Any]] = None,
    mrope_delta: int = 0,
    has_mrope_delta: bool = False,
) -> AsyncTapCommitFuture:
    """Async D2H + background commit of ``h_chunk[1::2]`` / stride-page prefix checkpoints."""
    np = _np()
    bt = tuple(int(b) for b in block_table)
    s0, q0, ps, sp = int(seq_len), int(q_len), int(page_size), max(1, int(stride_pages))
    toks = tuple(int(t) for t in ple_tokens)
    hist_pref = tuple(int(t) for t in ple_history_prefix)
    ob0_taps = tuple(np.array(x, dtype=np.int32, copy=True) for x in open_blk_pos0_by_tap) if open_blk_pos0_by_tap is not None else None

    dev_leaves: List[Any] = []
    seen_ids: Set[int] = set()
    for tree in (
        tap_payload.tap_kv_lens, tap_payload.gdn_h_taps, tap_payload.gdn_conv_taps,
        tap_payload.ple_conv_taps, tap_payload.qsa_ring_taps,
    ):
        _collect_tap_device_leaves(tree, dev_leaves, seen_ids)
    addr_leaves: List[Any] = []
    for arr in dev_leaves:
        if spmd_mesh.is_fully_addressable(arr):
            addr_leaves.append(arr)

    def _commit() -> Tuple[Tuple[int, ...], ...]:
        if ps <= 0 or q0 <= 0 or (store._max_entries <= 0 and not store._enable_disk_cache):
            return ()
        host_map: Dict[int, Any] = {}
        if addr_leaves:
            import jax
            for arr in addr_leaves:
                if "copy_to_host_async" in dir(arr):
                    arr.copy_to_host_async()
            fetched = jax.device_get(addr_leaves)
            for src_a, dst_h in zip(addr_leaves, fetched):
                host_map[id(src_a)] = np.asarray(dst_h)
        kv_lens_raw = _materialize_tap_tree(tap_payload.tap_kv_lens, host_map)
        if kv_lens_raw is None:
            return ()
        kv_lens = np.asarray(kv_lens_raw, dtype=np.int32).reshape(-1)
        gh_h = _materialize_tap_tree(tap_payload.gdn_h_taps, host_map)
        gc_h = _materialize_tap_tree(tap_payload.gdn_conv_taps, host_map)
        pc_h = _materialize_tap_tree(tap_payload.ple_conv_taps, host_map)
        qr_h = _materialize_tap_tree(tap_payload.qsa_ring_taps, host_map)
        saved: List[Tuple[int, ...]] = []
        end_kv = s0 + q0
        for ti in range(int(kv_lens.shape[0])):
            kv_len = int(kv_lens[ti])
            if kv_len <= s0 or kv_len > end_kv or (kv_len % ps) != 0:
                continue
            n_blk = kv_len // ps
            if sp > 1 and (n_blk % sp) != 0:
                continue
            if n_blk <= 0 or n_blk > len(bt):
                continue
            ob0 = ob0_taps[ti] if (ob0_taps is not None and ti < len(ob0_taps)) else np.zeros((3,), dtype=np.int32)
            ckpt = PrefixCheckpoint(
                gdn_conv=_extract_layer_tap_dict(gc_h, ti, gdn_layers, copy_slices=False),
                gdn_recurrent=_extract_layer_tap_dict(gh_h, ti, gdn_layers, copy_slices=False),
                ple_conv=_extract_layer_tap_dict(pc_h, ti, ple_layers, copy_slices=False),
                ple_history=_ple_history_at_kv(toks, s0, q0, kv_len, ple_keep, hist_pref),
                qsa_ring=_extract_layer_tap_dict(qr_h, ti, qsa_layers, copy_slices=False),
                open_blk_pos0=ob0,
                mrope_delta=int(mrope_delta),
                has_mrope_delta=bool(has_mrope_delta),
            )
            key = bt[:n_blk]
            store.save(key, ckpt, _owned=True)
            saved.append(key)
        return tuple(saved)

    return store._submit_async(_commit)


def sync_before_snapshot_or_restore(owner: Any) -> None:
    if owner is None:
        return
    if "_prefix_ckpt_obj" in dir(owner) and owner._prefix_ckpt_obj is not None:
        owner._prefix_ckpt_obj.join_pending_commit()
    if owner._prefill_spmd is not None:
        owner._prefill_spmd.join_pending_commit()
    if owner._decode_rs is not None and owner._decode_rs._stacked is not None:
        owner._decode_rs.adopt_to_store()


def snapshot_slot_checkpoint(owner: Any, slot: int) -> PrefixCheckpoint:
    sync_before_snapshot_or_restore(owner)
    sl = int(slot)
    snap = owner._store.snapshot_slot(sl)
    hist = tuple(int(t) for t in ((owner._ple_history[sl] if sl in owner._ple_history else None) or ()))
    return PrefixCheckpoint(
        gdn_conv=snap.gdn_conv, gdn_recurrent=snap.gdn_recurrent, ple_conv=snap.ple_conv,
        ple_history=hist, qsa_ring=snap.qsa_ring, open_blk_pos0=snap.open_blk_pos0,
        mrope_delta=int(snap.mrope_delta), has_mrope_delta=bool(snap.has_mrope_delta),
    )


def restore_slot_checkpoint(
    owner: Any, slot: int, ckpt: PrefixCheckpoint, *, only_tags: Optional[Set[str]] = None, sync_all_pools: bool = True,
) -> None:
    sync_before_snapshot_or_restore(owner)
    if owner._decode_rs is not None and owner._decode_rs._stacked is not None:
        owner._decode_rs.disengage()
    sl, store = int(slot), owner._store
    fallback_dev = None if owner._seg_weights is None else owner._seg_weights.device_of
    has_rope = only_tags is None or "indexer_rope_positions" in only_tags
    snap = pools_store.SlotStateSnapshot(
        gdn_conv=(ckpt.gdn_conv if (only_tags is None or "linear" in only_tags) else {}),
        gdn_recurrent=(ckpt.gdn_recurrent if (only_tags is None or "linear" in only_tags) else {}),
        ple_conv=(ckpt.ple_conv if (only_tags is None or "ple_conv_state" in only_tags) else {}),
        qsa_ring=(ckpt.qsa_ring if (only_tags is None or "indexer_state" in only_tags) else {}),
        open_blk_pos0=(ckpt.open_blk_pos0 if has_rope else store.open_blk_pos0[sl]),
        mrope_delta=(ckpt.mrope_delta if has_rope else int(store.mrope_delta[sl])),
        has_mrope_delta=(ckpt.has_mrope_delta if has_rope else bool(store.has_mrope_delta[sl])),
    )
    store.restore_slot(sl, snap, device_of=_slot_device_of(store, fallback_dev))
    if only_tags is None or "ple_ngram_ctx" in only_tags:
        if ckpt.ple_history:
            owner._ple_history[sl] = [int(t) for t in ckpt.ple_history]
        else:
            owner._ple_history.pop(sl, None)
    if owner.pools is not None and sync_all_pools:
        pools_store.sync_device_pools(owner.pools, store)


def maybe_restore_partial_prefix_checkpoints(
    ckpt_store: Optional[Qwen38PrefixCkptStore], owner: Any, batch: Any, slots: Optional[Sequence[int]],
    partial_missing: Mapping[int, Set[str]], preimp: Set[int], page_size: int,
) -> int:
    if ckpt_store is None or len(ckpt_store) == 0 or int(page_size) <= 0 or not slots or not partial_missing:
        return 0
    restored = 0
    for s, sl_raw in enumerate(slots):
        sl, kv_s = int(sl_raw), int(batch.seq_lens[s])
        if kv_s <= 0 or sl in preimp or sl not in partial_missing:
            continue
        if (ckpt := ckpt_store.lookup_prefix(batch.block_tables[s], kv_s, int(page_size))) is None:
            continue
        restore_slot_checkpoint(owner, sl, ckpt, only_tags=partial_missing[sl], sync_all_pools=False)
        preimp.add(sl)
        restored += 1
    if restored and owner.pools is not None and "_sync_slot_state_pools" in dir(owner):
        owner._sync_slot_state_pools()
    return restored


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
    total_tokens, raw_pos, positions_all = int(cu_q[-1]), (inputs[INPUT_POSITIONS] if INPUT_POSITIONS in inputs else None), None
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
    raw_pc = inputs["prefill_chunk"] if "prefill_chunk" in inputs else None
    if raw_pc not in (None, 0, False, "", "0") and (type(raw_pc) is not int or raw_pc < 1):
        raise ValueError(f"prefill_chunk must be positive int, got {raw_pc!r}")
    capture_aux = bool(INPUT_CAPTURE_AUX_HIDDEN in inputs and inputs[INPUT_CAPTURE_AUX_HIDDEN])
    last_only, rids = bool(INPUT_LAST_TOKEN_ONLY in inputs and inputs[INPUT_LAST_TOKEN_ONLY]) and not capture_aux, batch_meta.explicit_row_request_ids(inputs)
    raw_single_rid = inputs[INPUT_REQUEST_ID] if INPUT_REQUEST_ID in inputs else None
    raw_q_lens = inputs[INPUT_Q_LENS] if INPUT_Q_LENS in inputs else None
    raw_cbt = inputs[INPUT_CACHE_BLOCK_TABLES] if INPUT_CACHE_BLOCK_TABLES in inputs else None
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


def execute_boundary_split_forward(runner: Any, plan: BoundarySplitPlan) -> Tuple[Any, async_chain.ForwardMeta]:
    """Execute a pre-validated ``BoundarySplitPlan`` across chunked device forwards."""
    np = _np()
    invalidate_overwritten_blocks(
        runner.prefix_ckpt, plan.seq_lens, plan.cu_q, plan.block_tables, int(runner.kv_page_tokens), q_lens=plan.q_lens
    )
    sample_parts, aux_parts = [], []
    for emit, sub_inputs in plan.steps:
        sample, aux, sub_meta = runner._dispatch_step(sub_inputs)
        if not emit:
            continue
        n_sub = int(sub_meta.total_tokens)
        sl_spec = (max(0, n_sub - 1), n_sub) if plan.last_only else (0, n_sub)
        sample_parts.append((sample, sl_spec))
        if plan.capture_aux and aux is not None:
            aux_parts.append((aux, sl_spec))

    hidden_sz = int(runner.qwen38_config.hidden_size)
    aux_sz = int(runner.qwen38_config.hc_dim)
    if sample_parts and any(type(p).__module__.startswith(("jax", "jaxlib")) or async_chain.DeviceFuture in type(p).__mro__ for p, _ in sample_parts):
        fut: Any = async_chain.ChunkedTensorFuture(sample_parts, aux_parts, hidden_size=hidden_sz, aux_size=aux_sz)
        n_out = int(fut.shape[0])
        return fut, async_chain.make_forward_meta(n_out, n_out, hidden_sz, mode=str(plan.mode), num_seqs=len(plan.seq_lens), bucket=None)

    def _cat_np(parts: List[Tuple[Any, Tuple[int, int]]], width: int) -> Any:
        if not parts:
            return np.zeros((0, width), dtype=np.float32)
        slices = [np.asarray(p)[lo:hi] for p, (lo, hi) in parts]
        return slices[0] if len(slices) == 1 else np.concatenate(slices, axis=0)

    sample_out = _cat_np(sample_parts, hidden_sz)
    fut = (
        async_chain.MultiTensorFuture(sample_out, _cat_np(aux_parts, aux_sz))
        if (plan.capture_aux and aux_parts)
        else async_chain.ensure_future(sample_out)
    )
    n_out = int(sample_out.shape[0])
    return fut, async_chain.make_forward_meta(n_out, n_out, hidden_sz, mode=str(plan.mode), num_seqs=len(plan.seq_lens), bucket=None)


def run_boundary_split_forward(runner: Any, inputs: Mapping[str, Any], mode: str) -> Tuple[Any, async_chain.ForwardMeta]:
    """Split boundary-crossing prefill at ``page_size`` boundaries so full blocks checkpoint cleanly."""
    return execute_boundary_split_forward(runner, plan_boundary_split_forward(runner, inputs, mode))
