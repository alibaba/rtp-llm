# -*- coding: utf-8 -*-
"""Host CacheStore <-> TPU Worker multi-tag KV & opaque-state sync and PD seam (L2)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import torch

from ...protocol import METHOD_KV_READ, METHOD_KV_WRITE, MODE_PREFILL, WorkerClient
from ..config.engine_config import cfg_bool, cfg_value
from .parallel import format_wire_tag, rpa_packed_block_bytes, rpa_packed_shape, run_units, tensor_to_bytes

LAYOUT_MHA, LAYOUT_MLA, LAYOUT_OPAQUE = "mha", "mla", "opaque"
_VALID_LAYOUTS = frozenset({LAYOUT_MHA, LAYOUT_MLA, LAYOUT_OPAQUE})
CFG_CHUNK_MIB, CFG_STREAMS = "pd_native_chunk_mib", "pd_native_streams"
_MAX_IO_CONNS = 6
CFG_NATIVE_LAYER_PUBLISH, CFG_PD_PUBLICATION_TIMEOUT_MS = "pd_native_layer_publish", "pd_publication_timeout_ms"
ENV_ROLE_TYPE, ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS = "ROLE_TYPE", "RTP_LLM_CACHE_STORE_PUBLICATION_TIMEOUT_MS"
_LOGGER = logging.getLogger(__name__)
MHA_ALLOWED_DTYPES = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)


class PdSeamError(Exception):
    """Native CacheStore/KV-sync hook wiring or publication failure."""


class LayerViewEntry(NamedTuple):
    layer_id: int
    kv_tensor: torch.Tensor
    scale_tensor: Optional[torch.Tensor]
    layout: str
    kv_wire_block_bytes: int
    scale_block_bytes: int
    expected_block_bytes: Optional[int] = None

    @property
    def total_wire_block_bytes(self) -> int:
        return self.kv_wire_block_bytes + self.scale_block_bytes


class GroupLayerPlan(NamedTuple):
    tag: str
    layout: str
    entries: Tuple[LayerViewEntry, ...]
    explicit_tag: bool

    @property
    def capacity(self) -> int:
        return int(self.entries[0].kv_tensor.shape[0])


def _u8_view(t: torch.Tensor, rb: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8).set_(t.untyped_storage(), int(t.storage_offset() * t.element_size()), (int(t.shape[0]), rb), (rb, 1))

def _u8_buf(raw: bytes, shape: Tuple[int, ...], dt: torch.dtype = torch.uint8) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=dt).view(*shape)

def _norm_role(v: Any) -> str:
    return str(v).strip().upper().rsplit(".", 1)[-1]

def pd_native_layer_publish_enabled(cfg: Optional[Dict[str, Any]] = None) -> bool:
    return cfg_bool(cfg, CFG_NATIVE_LAYER_PUBLISH, False)

def _req(cond: bool, msg: str, exc: type = RuntimeError) -> None:
    if not cond:
        raise exc(msg)

def _validate_scale(scale: Any, pages: int, *, allow: bool) -> Tuple[Optional[torch.Tensor], int]:
    if scale is None or int(scale.numel()) == 0:
        return None, 0
    _req(allow, "native TPU PD quantized KV scale is not valid on bf16 MHA cache")
    _req(scale.device.type == "cpu" and scale.is_contiguous() and scale.ndim >= 2 and int(scale.shape[0]) == int(pages), "native TPU PD KV scale must be a contiguous CPU tensor [pages,...]")
    return scale, int(scale.stride(0) * scale.element_size())

def _infer_tag_layout(kv_cache: Any, tag: str) -> str:
    for layer in range(int(kv_cache.layer_count)):
        for g in kv_cache.get_layer_cache_groups(layer):
            if g.tag == tag:
                t = g.kv_cache_base
                return LAYOUT_MHA if (t.ndim == 5 and t.shape[1] == 2 and t.dtype in MHA_ALLOWED_DTYPES) else LAYOUT_OPAQUE
    return LAYOUT_OPAQUE


def resolve_group_layers(kv_cache: Any, tag: Optional[str] = None, head_dim: Optional[int] = None, layout: Optional[str] = None, *, _auto_hd: bool = False) -> GroupLayerPlan:
    _req(kv_cache is not None, "native TPU PD requires the engine KV cache host views")
    count = int(kv_cache.layer_count)
    _req(count > 0 and kv_cache.get_layer_cache_groups is not None, "native TPU PD requires per-layer cache group access")
    getter = kv_cache.get_layer_cache_groups
    norm = LAYOUT_MHA if layout is None else str(layout).strip().lower()
    _req(norm in _VALID_LAYOUTS, f"unsupported native TPU PD layout={layout!r}", ValueError)
    if norm == LAYOUT_MHA:
        _req(not (tag is None and head_dim is not None), "native TPU PD head_dim binding requires a cache-group tag")
        _req(not (tag is not None and head_dim is None and not _auto_hd), "native TPU PD tag-bound cache selection requires explicit kv_cache_head_dim")
        target_tag = tag
    else:
        target_tag = str(tag).strip() if tag is not None else ""
        _req(bool(target_tag), f"native TPU PD {norm} layout requires an explicit cache-group tag")
    entries, disc_tag, geom_sig, pages_exp = [], None, None, None
    for layer in range(count):
        groups = list(getter(layer))
        if target_tag is None:
            _req(len(groups) == 1, "native TPU PD currently supports one MHA cache group")
            view = groups[0]
        else:
            m = [g for g in groups if g.tag == target_tag]
            _req(len(m) <= 1, f"native TPU PD tag {target_tag!r} matched {len(m)} cache groups on layer {layer}")
            view = m[0] if m else None
        if view is None:
            continue
        t = view.kv_cache_base
        if norm == LAYOUT_MHA:
            _req(t.device.type == "cpu" and t.dtype in MHA_ALLOWED_DTYPES and t.ndim == 5 and t.shape[1] == 2, "native TPU PD requires CPU bf16/fp8 MHA cache [pages,2,heads,tokens,dim]")
            ed = 128 if tag is None else (int(t.shape[-1]) if (head_dim is None and _auto_hd) else int(head_dim))
            _req(ed > 0 and t.is_contiguous() and t.shape[-1] == ed, f"native TPU PD requires contiguous MHA cache with head_dim={ed} (got {tuple(t.shape)})")
            st, sb = _validate_scale(view.kv_scale_base, int(t.shape[0]), allow=(t.dtype != torch.bfloat16))
            sig = (view.tag, t.dtype, tuple(t.shape), None if st is None else (st.dtype, tuple(st.shape)))
            if geom_sig is None:
                disc_tag, geom_sig = view.tag, sig
            else:
                _req(geom_sig == sig, "native TPU PD cache groups must have identical geometry")
            kv_wire = rpa_packed_block_bytes(int(t.shape[3]), int(t.shape[2]), int(t.shape[4]), int(t.element_size()))
        else:
            _req(t.device.type == "cpu" and t.ndim >= 2 and int(t.shape[0]) > 0 and int(t[0].numel()) > 0, f"native TPU PD {norm} group {target_tag!r} requires CPU tensor [pages,...]")
            pages, row_b, elem_b = int(t.shape[0]), int(t.stride(0) * t.element_size()), int(t[0].numel() * t.element_size())
            _req(row_b >= elem_b and (t.ndim <= 2 or t[0].is_contiguous()) and (t.storage_offset() * t.element_size() + pages * row_b <= int(t.untyped_storage().nbytes())), f"native TPU PD {norm} group {target_tag!r} requires contiguous row storage")
            _req(pages_exp is None or pages == pages_exp, f"native TPU PD {norm} group {target_tag!r} page capacity mismatch ({pages} != {pages_exp})")
            pages_exp, (st, sb), kv_wire = pages, _validate_scale(view.kv_scale_base, pages, allow=True), row_b
        entries.append(LayerViewEntry(layer, t, st, norm, kv_wire, sb))
    _req(bool(entries), f"native TPU PD found no cache group with tag {target_tag!r}" if target_tag is not None else "native TPU PD found no MHA cache layers")
    return GroupLayerPlan(target_tag if target_tag is not None else str(disc_tag), norm, tuple(entries), target_tag is not None or layout is not None)


def resolve_transfer_plans(kv_cache: Any, *, tag: Optional[str] = None, head_dim: Optional[int] = None, tags: Optional[Sequence[str]] = None, layout: Optional[str] = None) -> List[GroupLayerPlan]:
    if tags is None:
        return [resolve_group_layers(kv_cache, tag=tag, head_dim=head_dim, layout=layout)]
    tag_list = list(dict.fromkeys(str(t).strip() for t in tags if str(t).strip()))
    _req(tag is None and bool(tag_list), "native TPU PD requires non-empty 'tags' without 'tag'", ValueError)
    return [resolve_group_layers(kv_cache, tag=t, head_dim=head_dim, layout=_infer_tag_layout(kv_cache, t) if layout is None else layout, _auto_hd=(layout is None)) for t in tag_list]


def normalize_blocks(blocks: Any, capacity: int) -> List[int]:
    out = list(dict.fromkeys(int(b) for b in blocks if int(b) != -1))
    _req(not any(b <= 0 or b >= capacity for b in out), "native TPU PD block outside the allocated pool", ValueError)
    return out


def chunk_blocks(blocks: Sequence[int], chunk_mib: int, page_bytes: int) -> List[List[int]]:
    step = max(1, (int(chunk_mib) * 1024 * 1024) // max(1, int(page_bytes)))
    return [list(blocks[i : i + step]) for i in range(0, len(blocks), step)]


def _mha_meta(t: torch.Tensor):
    it, h, tok, d = int(t.element_size()), int(t.shape[2]), int(t.shape[3]), int(t.shape[4])
    t_sz, hg, pk, da = rpa_packed_shape(tok, h, d, it)
    return h, tok, d, t_sz, hg, pk, da, hg * pk, (torch.int16 if it == 2 else torch.uint8)


def unpack_wire_chunk(
    entry: LayerViewEntry,
    chunk: Sequence[int],
    raw: bytes,
    *,
    expected_block_bytes: Optional[int] = None,
) -> None:
    n = len(chunk)
    _req(type(raw) in (bytes, bytearray, memoryview) and n > 0, "native TPU PD export returned an invalid byte count")
    exp_b = entry.expected_block_bytes if expected_block_bytes is None else int(expected_block_bytes)
    if exp_b is not None:
        _req(len(raw) == n * exp_b, "native TPU PD export returned an invalid byte count")
    idx, kv_exp, t = torch.tensor(chunk, dtype=torch.long), n * entry.kv_wire_block_bytes, entry.kv_tensor
    if entry.layout == LAYOUT_MHA:
        _req(len(raw) == n * entry.total_wire_block_bytes, "native TPU PD export returned an invalid byte count")
        h, tok, d, t_sz, hg, pk, da, h2a, vdt = _mha_meta(t)
        sl = _u8_buf(raw if entry.scale_block_bytes == 0 else raw[:kv_exp], (n, t_sz, hg, pk, da), vdt).reshape(n, t_sz, h2a, da)[:, :, : 2 * h, :d]
        t.view(vdt).index_copy_(0, idx, sl.reshape(n, tok, h, 2, d).permute(0, 3, 2, 1, 4).contiguous())
    else:
        u8 = _u8_view(t, entry.kv_wire_block_bytes)
        if len(raw) == n * entry.total_wire_block_bytes:
            u8.index_copy_(0, idx, _u8_buf(raw if entry.scale_block_bytes == 0 else raw[:kv_exp], (n, entry.kv_wire_block_bytes)))
        elif exp_b is None and entry.layout == LAYOUT_OPAQUE and entry.scale_block_bytes == 0 and len(raw) % n == 0 and 0 < (wbb := len(raw) // n) < entry.kv_wire_block_bytes:
            pad = torch.zeros((n, entry.kv_wire_block_bytes), dtype=torch.uint8)
            pad[:, :wbb] = _u8_buf(raw, (n, wbb))
            u8.index_copy_(0, idx, pad)
        else:
            raise RuntimeError("native TPU PD export returned an invalid byte count")
    if entry.scale_tensor is not None and entry.scale_block_bytes > 0:
        _u8_view(entry.scale_tensor, entry.scale_block_bytes).index_copy_(0, idx, _u8_buf(raw[kv_exp:], (n, entry.scale_block_bytes)))


def pack_wire_chunk(entry: LayerViewEntry, chunk: Sequence[int]) -> bytes:
    n, idx, t = len(chunk), torch.tensor(chunk, dtype=torch.long), entry.kv_tensor
    if entry.layout == LAYOUT_MHA:
        h, _tok, d, t_sz, _hg, _pk, da, h2a, vdt = _mha_meta(t)
        flat = t.view(vdt).index_select(0, idx).permute(0, 3, 2, 1, 4).reshape(n, t_sz, 2 * h, d)
        if h2a != 2 * h or da != d:
            pad = torch.zeros((n, t_sz, h2a, da), dtype=vdt)
            pad[:, :, : 2 * h, :d] = flat
            flat = pad
        kv_raw = tensor_to_bytes(flat)
    else:
        kv_raw = tensor_to_bytes(_u8_view(t, entry.kv_wire_block_bytes).index_select(0, idx))
    return kv_raw if (entry.scale_tensor is None or entry.scale_block_bytes == 0) else kv_raw + tensor_to_bytes(_u8_view(entry.scale_tensor, entry.scale_block_bytes).index_select(0, idx))


def _bounded_int_cfg(cfg: Any, key: str, default: int, hi: int) -> int:
    val = cfg_value(cfg, key)
    if val is None or not str(val).strip():
        return default
    try:
        parsed = int(str(val).strip())
    except ValueError as exc:
        raise ValueError(f"{key}={val!r} is not an int") from exc
    _req(1 <= parsed <= hi, f"{key}={val!r} must be within [1, {hi}]", ValueError)
    return parsed


def _chunk_mib(cfg: Any = None) -> int:
    return _bounded_int_cfg(cfg, CFG_CHUNK_MIB, 16, 128)


def _stream_count(cfg: Any = None) -> int:
    return _bounded_int_cfg(cfg, CFG_STREAMS, 4, 16)


@dataclass(frozen=True)
class _PrefillExportProgress:
    page_size: int
    exported_tokens: int
    complete_blocks: Tuple[int, ...]


class _PrefillExportTracker:
    """Bounded per-(request_id, tag, occurrence) incremental prefill export tracker."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[Tuple[int, str, int], _PrefillExportProgress] = OrderedDict()

    def snapshot(self, keys: Sequence[Tuple[int, str, int]]) -> Dict[Tuple[int, str, int], _PrefillExportProgress]:
        with self._lock:
            return {k: self._entries[k] for k in keys if k in self._entries}

    def commit(self, updates: Sequence[Tuple[Tuple[int, str, int], _PrefillExportProgress]]) -> None:
        with self._lock:
            for key, prog in updates:
                if prog.exported_tokens <= 0 or not prog.complete_blocks:
                    self._entries.pop(key, None)
                    continue
                self._entries[key] = prog
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)

    def clear_request(self, request_id: int) -> None:
        rid = int(request_id)
        with self._lock:
            for key in [k for k in self._entries if k[0] == rid]:
                self._entries.pop(key, None)

    def exported_blocks_for_request(self, request_id: int) -> Dict[str, Set[int]]:
        rid = int(request_id)
        out: Dict[str, Set[int]] = {}
        with self._lock:
            for (r, tag, _occ), prog in self._entries.items():
                if r == rid and prog.complete_blocks:
                    if tag not in out:
                        out[tag] = set()
                    out[tag].update(int(b) for b in prog.complete_blocks)
        return out

    def invalidate_blocks(self, block_ids: Sequence[int]) -> None:
        bset = {int(b) for b in block_ids if int(b) != -1}
        if not bset:
            return
        with self._lock:
            stale = [k for k, prog in self._entries.items() if any(b in bset for b in prog.complete_blocks)]
            for key in stale:
                self._entries.pop(key, None)


class NativePdBridge:
    """Thin Host-CacheStore <-> TPU-Worker RPC sync adapter for paged KV and opaque state."""

    supports_async = True

    def __init__(self, worker_addr, *, client=None):
        self._worker_addr, self._client, self._fetch_conn, self._lock, self._poisoned = worker_addr, client, None, threading.RLock(), None
        self._client_injected = client is not None
        self._io_cv = threading.Condition()
        self._active_io_blocks: Set[Tuple[str, int]] = set()
        self._active_io_conns = 0
        self._stream_pool: List[Any] = []
        self._batch_kv_layers: Optional[bool] = None
        self._prefill_export_tracker = _PrefillExportTracker()
        self.enabled, self.role, self.tp_rank = False, None, 0
        self.tp_size = self.cp_size = self.dp_size = self.ep_size = self.pp_size = self.world_size = 1
        self.prefill_parallel_mode = self.decode_parallel_mode = "single"

    def configure(self, model, role):
        from .parallel import configure_bridge
        configure_bridge(self, model, role)
        pm = model.py_model if (model is not None and "py_model" in dir(model)) else None
        if pm is not None and "supports_pd_prefix_cache" in dir(pm):
            self._batch_kv_layers = bool(pm.supports_pd_prefix_cache)
        else:
            self._batch_kv_layers = None

    def close(self) -> None:
        conns: List[Any] = []
        with self._lock:
            if self._client is not None and not self._client_injected:
                conns.append(self._client)
                self._client = None
            if self._fetch_conn is not None and not self._client_injected:
                conns.append(self._fetch_conn)
                self._fetch_conn = None
            conns.extend(self._stream_pool)
            self._stream_pool.clear()
        for c in conns:
            c.close()

    def _check_healthy(self):
        _req(self._poisoned is None, f"native TPU PD import failed; restart the worker and engine before reuse: {self._poisoned}")

    def _connection(self):
        if self._client is None:
            self._client = WorkerClient(*self._worker_addr)
        return self._client

    def _prepare_conn(self) -> Any:
        with self._lock:
            self._check_healthy()
            return self._connection()

    def _ensure_fetch_conn(self) -> Any:
        with self._lock:
            self._check_healthy()
            if self._client_injected:
                return self._client
            if self._fetch_conn is None:
                self._fetch_conn = self._new_stream_client()
            return self._fetch_conn

    def _conn_only(self) -> Any:
        with self._lock:
            return self._connection()

    def _acquire_io_reservation(self, block_keys: Set[Tuple[str, int]], need_conns: int, deadline: float) -> None:
        if not block_keys and need_conns <= 0:
            return
        with self._io_cv:
            while (block_keys and bool(self._active_io_blocks & block_keys)) or (
                need_conns > 0 and self._active_io_conns + need_conns > _MAX_IO_CONNS
            ):
                rem = self._remaining(deadline)
                self._io_cv.wait(timeout=rem)
            if block_keys:
                self._active_io_blocks.update(block_keys)
            if need_conns > 0:
                self._active_io_conns += need_conns

    def _release_io_reservation(self, block_keys: Set[Tuple[str, int]], need_conns: int) -> None:
        if not block_keys and need_conns <= 0:
            return
        with self._io_cv:
            if block_keys:
                self._active_io_blocks.difference_update(block_keys)
            if need_conns > 0:
                self._active_io_conns = max(0, self._active_io_conns - need_conns)
            self._io_cv.notify_all()

    def _new_stream_client(self):
        return WorkerClient(*self._worker_addr)

    def _acquire_stream_client(self):
        with self._lock:
            if self._stream_pool:
                return self._stream_pool.pop()
        return self._new_stream_client()

    def _release_stream_clients(self, leased: Sequence[Any], *, ok: bool) -> None:
        if ok:
            excess: List[Any] = []
            with self._lock:
                for c in leased:
                    if len(self._stream_pool) < _MAX_IO_CONNS:
                        self._stream_pool.append(c)
                    else:
                        excess.append(c)
            for c in excess:
                c.close()
            return
        with self._lock:
            pooled = list(self._stream_pool)
            self._stream_pool.clear()
        seen: Set[int] = set()
        for c in (*leased, *pooled):
            if id(c) not in seen:
                seen.add(id(c))
                c.close()

    def _locked(self, fn):
        return fn(self._prepare_conn())

    def health(self):
        return self._conn_only().health()

    def forward(self, payload):
        return self._locked(lambda c: c.forward(payload))

    def forward_submit(self, inputs, client_window=None, timeout=None):
        kw = {k: v for k, v in (("client_window", client_window), ("timeout", timeout)) if v is not None}
        return self._locked(lambda c: c.forward_submit(inputs, **kw))

    def forward_fetch(self, handle, block=True, timeout_ms=None, timeout=None):
        kw = {k: v for k, v in (("timeout_ms", timeout_ms), ("timeout", timeout)) if v is not None}
        return self._ensure_fetch_conn().forward_fetch(handle, block=block, **kw)

    def forward_reset(self, timeout=None):
        kw = {"timeout": timeout} if timeout is not None else {}
        res = self._conn_only().send_request("forward_reset", **kw)
        with self._lock:
            self._poisoned = None
        return res

    def send_request(self, method, params=None, timeout=None):
        kw = {k: v for k, v in (("params", params), ("timeout", timeout)) if v is not None}
        return self._locked(lambda c: c.send_request(method, **kw))

    def mtp_propose(self, inputs):
        return self._locked(lambda c: c.mtp_propose(inputs))

    def mtp_commit(self, inputs, timeout=None):
        t0 = time.perf_counter()
        kw = {"timeout": timeout} if timeout is not None else {}
        try:
            return self._locked(lambda c: c.mtp_commit(inputs, **kw))
        finally:
            print(f"[native-pd] mtp_commit wall_ms={(time.perf_counter() - t0) * 1000.0:.1f}", flush=True)

    def mtp_commit_and_propose(self, inputs, timeout=None):
        kw = {"timeout": timeout} if timeout is not None else {}
        return self._locked(lambda c: c.mtp_commit_and_propose(inputs, **kw))

    def mtp_round_submit(self, inputs, timeout=None):
        kw = {"timeout": timeout} if timeout is not None else {}
        return self._locked(lambda c: c.mtp_round_submit(inputs, **kw))

    def mtp_round_fetch(self, handle, block=True, timeout_ms=None, timeout=None):
        kw = {k: v for k, v in (("timeout_ms", timeout_ms), ("timeout", timeout)) if v is not None}
        return self._locked(lambda c: c.mtp_round_fetch(handle, block=block, **kw))

    def poison(self, reason: str) -> None:
        with self._lock:
            self._poisoned = str(reason)[:1024]

    def copy_blocks(self, source, target, layers=None):
        conn = self._prepare_conn()
        try:
            res = conn.kv_copy(source, target) if layers is None else conn.kv_copy(source, target, layers=list(layers))
            _req(type(res) is dict and ("copied_blocks" in res and res["copied_blocks"] == len(source)) and ("completed" in res and res["completed"] is True), "worker did not acknowledge completed KV copy")
        except Exception as exc:
            self.poison(str(exc))
            raise
        self._prefill_export_tracker.invalidate_blocks(target)

    @staticmethod
    def _remaining(deadline: float) -> float:
        _req((rem := deadline - time.monotonic()) > 0, "native TPU PD staging deadline exceeded", TimeoutError)
        return rem

    @staticmethod
    def _layers(kv_cache, tag=None, head_dim=None, *, layout=None):
        p = resolve_group_layers(kv_cache, tag=tag, head_dim=head_dim, layout=layout)
        return p.tag, [(e.layer_id, e.kv_tensor) for e in p.entries]

    def _wire_tag_for(self, plan, entry, *, tag_map=None):
        mapped = tag_map[plan.tag] if (tag_map and plan.tag in tag_map) else plan.tag
        return format_wire_tag(mapped if (plan.explicit_tag or mapped != plan.tag) else None, tp_rank=self.tp_rank, tp_size=self.tp_size, scale_block_bytes=entry.scale_block_bytes)

    @staticmethod
    def validate_expected_block_bytes(plans, expected_by_tag, *, tag_map=None):
        for plan in (plans if expected_by_tag else ()):
            wt = tag_map[plan.tag] if (tag_map and plan.tag in tag_map) else plan.tag
            if wt in expected_by_tag and expected_by_tag[wt] is not None:
                exp = expected_by_tag[wt]
                for e in plan.entries:
                    _req(e.total_wire_block_bytes == int(exp), f"native TPU PD block byte mismatch for tag {plan.tag!r} (worker={wt!r}, layer={e.layer_id}): host={e.total_wire_block_bytes} vs worker={int(exp)}")

    def _group_plan_entries(self, plan: GroupLayerPlan, *, tag_map: Optional[Mapping[str, str]], expected_by_tag: Optional[Mapping[str, int]]) -> List[Tuple[Optional[str], Tuple[LayerViewEntry, ...]]]:
        wt = tag_map[plan.tag] if (tag_map and plan.tag in tag_map) else plan.tag
        exp_b = expected_by_tag[wt] if (expected_by_tag and wt in expected_by_tag) else None
        entries = [e._replace(expected_block_bytes=int(exp_b)) if exp_b is not None else e for e in plan.entries]
        batch_ok = (self._batch_kv_layers is True) or (self._batch_kv_layers is None and len(entries) > 8)
        if not batch_ok or len(entries) <= 1:
            return [(self._wire_tag_for(plan, e, tag_map=tag_map), (e,)) for e in entries]
        grouped: Dict[Tuple[Optional[str], int, Optional[int]], List[LayerViewEntry]] = OrderedDict()
        for e in entries:
            wtag = self._wire_tag_for(plan, e, tag_map=tag_map)
            sig = (wtag, e.total_wire_block_bytes, e.expected_block_bytes)
            if sig not in grouped:
                grouped[sig] = []
            grouped[sig].append(e)
        return [(sig[0], tuple(es)) for sig, es in grouped.items()]

    def _run_io(self, *, allowed_roles: Tuple[str, ...], timeout_ms: float, plans_fn, blocks_for, chunk_fn, tag_map, on_staged, poison_on_err: bool, log_prefix: str, expected_by_tag: Optional[Mapping[str, int]] = None, defer_final_sync: bool = False):
        role_ok = self.role in allowed_roles and (self.enabled or self.role == "PDFUSION")
        _req(role_ok, f"native TPU PD requires a configured {'/'.join(allowed_roles)} bridge")
        with self._lock:
            self._check_healthy()
            primary_client = self._connection() if self._client_injected else None
        started, deadline = time.monotonic(), time.monotonic() + timeout_ms / 1000.0
        reserved_keys: Set[Tuple[str, int]] = set()
        reserved_conns = writes_started = writes_acked = 0
        leased: List[Any] = []
        io_ok = False
        try:
            plans, cmib, streams, units, tb, tl, flock = plans_fn(), _chunk_mib(), _stream_count(), [], 0, 0, threading.Lock()
            io_keys: Set[Tuple[str, int]] = set()
            for p in plans:
                nb = normalize_blocks(blocks_for(p), p.capacity)
                if not nb:
                    continue
                tb, tl = tb + len(nb), tl + len(p.entries)
                for b in nb:
                    io_keys.add((p.tag, b))
                for wtag, grp in self._group_plan_entries(p, tag_map=tag_map, expected_by_tag=expected_by_tag):
                    chunks = chunk_blocks(nb, cmib, max(1, len(grp) * grp[0].total_wire_block_bytes))
                    if chunks:
                        units.append((p, grp, wtag, chunks))

            final_op: Any = None
            total_chunks = sum(len(u[3]) for u in units)
            if defer_final_sync and total_chunks > 1:
                pick = next((idx for idx in range(len(units) - 1, -1, -1) if units[idx][0].layout == LAYOUT_MHA), len(units) - 1)
                pf, gf, wtf, chs = units[pick]
                last_ch = chs.pop()
                final_op = (pf, gf, wtf, last_ch, not chs)
                if not chs:
                    units.pop(pick)

            raw_st = cfg_value(None, CFG_STREAMS)
            eff_streams = 1 if (streams <= 1 or (self._client_injected and (raw_st is None or not str(raw_st).strip()))) else min(streams, _MAX_IO_CONNS)
            stream_limit = 0 if not units else min(eff_streams, len(units))
            need_conns = max(0, max(stream_limit, 1 if final_op is not None else 0) - (1 if self._client_injected else 0))
            self._acquire_io_reservation(io_keys, need_conns, deadline)
            reserved_keys, reserved_conns = io_keys, need_conns
            with self._lock:
                self._check_healthy()

            def _cfor(i: int):
                if i == 0 and primary_client is not None:
                    return primary_client
                c = self._acquire_stream_client()
                with flock:
                    leased.append(c)
                return c

            def _exec_chunk(client: Any, grp: Tuple[LayerViewEntry, ...], ch: List[int], wtag: Optional[str], wait_sync: bool) -> int:
                nonlocal writes_started, writes_acked
                if poison_on_err:
                    with flock:
                        writes_started += 1
                nbytes = chunk_fn(client, grp, ch, wtag, deadline, wait_sync)
                if poison_on_err:
                    with flock:
                        writes_acked += 1
                return nbytes

            def _handle(client, unit):
                plan, grp, wtag, chunks = unit
                wait_sync = (not defer_final_sync) or (total_chunks == 1)
                ub = sum(_exec_chunk(client, grp, ch, wtag, wait_sync) for ch in chunks)
                if on_staged is not None and not (final_op is not None and final_op[1] is grp):
                    for entry in grp:
                        on_staged(entry.layer_id)
                return ub, len(chunks)

            res = run_units(units, stream_count=stream_limit or 1, client_for=_cfor, handle=_handle) if units else []
            if final_op is not None:
                _pf, gf, wtf, last_ch, _fire_staged = final_op
                c_last = primary_client if primary_client is not None else _cfor(0)
                ub_f = _exec_chunk(c_last, gf, last_ch, wtf, True)
                if on_staged is not None:
                    for entry in gf:
                        on_staged(entry.layer_id)
                res.append((ub_f, 1))
            io_ok = True
            moved, rpcs, el = sum(r[0] for r in res), sum(r[1] for r in res), time.monotonic() - started
            print(f"[native-pd] {log_prefix}={tb} layers={tl} bytes={moved} rpcs={rpcs} wall_s={el:.3f} rate_MiB_s={moved / el / 1048576.0 if moved and el > 0 else 0.0:.1f}", flush=True)
        except Exception as exc:
            if poison_on_err and writes_started > writes_acked:
                self.poison(str(exc))
            raise
        finally:
            self._release_stream_clients(leased, ok=io_ok)
            self._release_io_reservation(reserved_keys, reserved_conns)

    def _read_chunk(self, c: Any, grp: Any, ch: List[int], wtag: Optional[str], dl: float, _wait_sync: bool = False) -> int:
        entries = grp if type(grp) is tuple else (grp,)
        params: Dict[str, Any] = {"blocks": ch, "layers": [e.layer_id for e in entries]}
        if wtag is not None:
            params["tag"] = wtag
        raw = c.send_request(METHOD_KV_READ, params, timeout=self._remaining(dl))
        if len(entries) == 1:
            unpack_wire_chunk(entries[0], ch, raw)
            return len(raw)
        _req(type(raw) is bytes and len(raw) % len(entries) == 0, "native TPU PD batched export returned an invalid byte count")
        step = len(raw) // len(entries)
        for idx, e in enumerate(entries):
            unpack_wire_chunk(e, ch, raw[idx * step : (idx + 1) * step])
        return len(raw)

    def export_prefill(self, kv_cache, blocks, timeout_ms, on_layer_staged=None, tag=None, head_dim=None, *, tags=None, layout=None, tag_map=None, expected_by_tag=None):
        bmap = type(blocks) is dict
        def _plans():
            ps = resolve_transfer_plans(kv_cache, tag=tag, head_dim=head_dim, tags=list(blocks.keys()) if (bmap and tags is None and tag is None) else tags, layout=layout)
            _req(not (bmap and (set(blocks) - {p.tag for p in ps})), "native TPU PD export contains an unknown cache group")
            return ps
        self._run_io(allowed_roles=("PREFILL",), timeout_ms=timeout_ms, plans_fn=_plans, blocks_for=lambda p: (blocks[p.tag] if p.tag in blocks else []) if bmap else blocks, chunk_fn=self._read_chunk, tag_map=tag_map, on_staged=on_layer_staged, poison_on_err=False, log_prefix="export end blocks", expected_by_tag=expected_by_tag)

    def export_local_cache(self, kv_cache, request_id, blocks_by_tag, timeout_ms, tag=None, head_dim=None, *, tags=None, layout=None, tag_map=None, expected_by_tag=None):
        """Export completed TPU HBM blocks into host staging buffers before Memory/Disk admission."""
        if self.role == "DECODE":
            if request_id is not None:
                self._prefill_export_tracker.clear_request(int(request_id))
            return 0
        done_by_tag = self._prefill_export_tracker.exported_blocks_for_request(int(request_id)) if request_id is not None else {}
        def _plans():
            ps = resolve_transfer_plans(kv_cache, tag=tag, head_dim=head_dim, tags=list(blocks_by_tag.keys()) if (tags is None and tag is None) else tags, layout=layout)
            allowed = {p.tag for p in ps}
            _req(not ((tag is None or tags is not None) and (set(blocks_by_tag) - allowed)), "native TPU PD local-cache export contains an unknown cache group")
            _req(not (tag is not None and tags is None and (allowed - set(blocks_by_tag))), "native TPU PD local-cache export missing requested cache group")
            return ps
        ps_chk = _plans()
        def _filtered_blocks(p: GroupLayerPlan) -> List[int]:
            raw_b = blocks_by_tag[p.tag] if p.tag in blocks_by_tag else []
            if not done_by_tag:
                return raw_b
            done = done_by_tag[p.tag] if p.tag in done_by_tag else (done_by_tag["default"] if (len(ps_chk) == 1 and "default" in done_by_tag) else None)
            return [b for b in raw_b if int(b) not in done] if done else raw_b
        if done_by_tag and all(not normalize_blocks(_filtered_blocks(p), p.capacity) for p in ps_chk):
            if request_id is not None:
                self._prefill_export_tracker.clear_request(int(request_id))
            return 0
        self._run_io(allowed_roles=("PREFILL", "PDFUSION"), timeout_ms=timeout_ms, plans_fn=_plans, blocks_for=_filtered_blocks, chunk_fn=self._read_chunk, tag_map=tag_map, on_staged=None, poison_on_err=False, log_prefix=f"request={request_id} exported_local_blocks", expected_by_tag=expected_by_tag)
        if request_id is not None:
            self._prefill_export_tracker.clear_request(int(request_id))

    def import_loaded(self, kv_cache, request_id, blocks_by_tag, timeout_ms, tag=None, head_dim=None, *, tags=None, layout=None, tag_map=None):
        def _plans():
            ps = resolve_transfer_plans(kv_cache, tag=tag, head_dim=head_dim, tags=tags, layout=layout)
            allowed = {p.tag for p in ps}
            _req(not ((tag is None or tags is not None) and (set(blocks_by_tag) - allowed)), "native TPU PD import contains an unknown cache group")
            _req(not (tag is not None and tags is None and (allowed - set(blocks_by_tag))), "native TPU PD import missing requested cache group")
            return ps
        def _write(c, grp, ch, wtag, dl, wait_sync: bool):
            entries = grp if type(grp) is tuple else (grp,)
            raw = b"".join(pack_wire_chunk(e, ch) for e in entries)
            params: Dict[str, Any] = {"blocks": ch, "layers": [e.layer_id for e in entries], "payload": raw, "wait_for_completion": bool(wait_sync)}
            if wtag is not None:
                params["tag"] = wtag
            res = c.send_request(METHOD_KV_WRITE, params, timeout=self._remaining(dl))
            _req(type(res) is dict and ("written" in res and res["written"] == len(raw)) and ((not wait_sync) or ("completed" in res and res["completed"] is True)), "native TPU PD worker did not acknowledge completed KV import")
            return len(raw)
        self._run_io(allowed_roles=("PREFILL", "DECODE", "PDFUSION"), timeout_ms=timeout_ms, plans_fn=_plans, blocks_for=lambda p: (blocks_by_tag[p.tag] if p.tag in blocks_by_tag else []), chunk_fn=_write, tag_map=tag_map, on_staged=None, poison_on_err=True, log_prefix=f"request={request_id} imported_blocks", defer_final_sync=True)
        self._prefill_export_tracker.invalidate_blocks([b for blks in blocks_by_tag.values() for b in blks])


def _host_seq(val: Any) -> Optional[List[Any]]:
    if val is None or type(val) in (list, tuple):
        return None if val is None else list(val)
    raw = val.tolist()
    return list(raw) if type(raw) in (list, tuple) else None


@dataclass(frozen=True)
class NativePdLayersSpec:
    """Host-only typed layer-selection arguments for NativePdBridge export/import calls."""

    tag: Optional[str] = None
    tags: Optional[Tuple[str, ...]] = None
    head_dim: Optional[int] = None
    layout: Optional[str] = None
    tag_map: Optional[Dict[str, str]] = None
    expected_block_bytes: Optional[Dict[str, int]] = None

    def has_layer_args(self) -> bool:
        return bool(self.tags or self.tag is not None or self.tag_map or self.layout is not None)


def resolve_native_pd_layers(model: Any) -> NativePdLayersSpec:
    ntags, tmap = model._native_pd_tags, model._native_pd_tag_map
    layout = model._native_pd_layout
    if layout is None and not ntags and model.config is not None and model.config.attn_config is not None and bool(model.config.attn_config.use_mla):
        layout = LAYOUT_MLA
    exp_b = model._native_pd_expected_block_bytes if "_native_pd_expected_block_bytes" in dir(model) else None
    return NativePdLayersSpec(
        tag=None if ntags else model._kv_cache_tag,
        tags=tuple(ntags) if ntags else None,
        head_dim=model._kv_cache_head_dim if (ntags or model._kv_cache_tag is not None) else None,
        layout=layout,
        tag_map=dict(tmap) if tmap else None,
        expected_block_bytes=dict(exp_b) if exp_b else None,
    )


def resolve_engine_role(role_type: Optional[Any] = None, model: Optional[Any] = None, environ: Optional[Dict[str, str]] = None) -> str:
    if role_type is not None:
        return _norm_role(role_type)
    if model is not None and model.parallelism_config is not None and model.parallelism_config.role_type is not None:
        return _norm_role(model.parallelism_config.role_type)
    env = os.environ if environ is None else environ
    return _norm_role(env[ENV_ROLE_TYPE]) if (ENV_ROLE_TYPE in env and env[ENV_ROLE_TYPE]) else "PDFUSION"


def install_engine_pd_seam(model: Optional[Any] = None, *, role_type: Optional[str] = None, environ: Optional[Dict[str, str]] = None) -> None:
    if model is None or model.py_model is None or model.py_model._native_pd_bridge is None:
        return None
    role, bridge = resolve_engine_role(role_type, model, environ), model.py_model._native_pd_bridge
    bridge.configure(model, role)
    if bridge.enabled:
        _LOGGER.info("TPU PD native cache-store transport armed: role=%s", role)
    return None


def layer_cache_groups(kv_cache: Any, num_layers: int) -> List[Tuple[int, List[Any]]]:
    if kv_cache is None or kv_cache.get_layer_cache_groups is None:
        raise PdSeamError("KVCache handle has no get_layer_cache_groups method")
    fn = kv_cache.get_layer_cache_groups
    return [(lid, list(fn(lid))) for lid in range(int(num_layers))]


_layer_cache_groups = layer_cache_groups


def write_layer_kv_group(writer: Any, layer_kv: Any, primary_attn: Any, attn_by_tag: Optional[Mapping[str, Any]]) -> None:
    target = attn_by_tag[layer_kv.tag] if (attn_by_tag is not None and layer_kv.tag and layer_kv.tag in attn_by_tag) else primary_attn
    writer.write(target.cache_store_inputs if target.cache_store_inputs is not None else primary_attn.cache_store_inputs, layer_kv)


def _plan_tag_export(
    attn: Any,
    seq_size_per_block: int,
    *,
    tag_key: str,
    primary_cs: Any = None,
    fallback_block_table: Any = None,
    tracker: Optional[_PrefillExportTracker] = None,
) -> Tuple[List[int], Tuple[Tuple[Tuple[int, str, int], _PrefillExportProgress], ...]]:
    inps, prefs, rows = (
        _host_seq(attn.input_lengths) or [],
        _host_seq(attn.prefix_lengths) or [],
        _host_seq(attn.kv_cache_block_id) or _host_seq(fallback_block_table) or [],
    )
    ctx = len(prefs) or len(inps)
    if ctx == 0:
        return [], ()
    _req(len(inps) >= ctx and len(rows) >= ctx, f"attention inputs shape mismatch: input_lengths={len(inps)} prefix_lengths={len(prefs)} block_rows={len(rows)}", PdSeamError)
    cs = attn.cache_store_inputs if ("cache_store_inputs" in dir(attn) and attn.cache_store_inputs is not None) else primary_cs
    raw_rids = cs.request_id if (cs is not None and "request_id" in dir(cs)) else None
    rids = _host_seq(raw_rids)
    keys: List[Optional[Tuple[int, str, int]]] = []
    req_keys: List[Tuple[int, str, int]] = []
    seen_rids: Dict[int, int] = {}
    if tracker is not None and rids is not None and len(rids) == ctx:
        for raw_rid in rids:
            if raw_rid is None or type(raw_rid) is bool:
                keys.append(None)
                continue
            rid = int(raw_rid)
            occ = seen_rids[rid] if rid in seen_rids else 0
            seen_rids[rid] = occ + 1
            key = (rid, tag_key, occ)
            keys.append(key)
            req_keys.append(key)
    else:
        keys = [None] * ctx
    prev_map = tracker.snapshot(req_keys) if (tracker is not None and req_keys) else {}
    raw_out: List[int] = []
    updates: List[Tuple[Tuple[int, str, int], _PrefillExportProgress]] = []
    for i in range(ctx):
        pref_tok = max(0, int(prefs[i] or 0)) if i < len(prefs) else 0
        inp_tok = max(0, int(inps[i] or 0))
        total_tok = pref_tok + inp_tok
        end_blk = (total_tok + seq_size_per_block - 1) // seq_size_per_block
        row_slice = [int(b) for b in rows[i][:end_blk]]
        skip_blks = 0
        key = keys[i]
        if key is not None and key in prev_map:
            prev = prev_map[key]
            if (
                prev.page_size == seq_size_per_block
                and pref_tok == prev.exported_tokens
                and len(prev.complete_blocks) > 0
                and len(row_slice) >= len(prev.complete_blocks)
                and tuple(row_slice[: len(prev.complete_blocks)]) == prev.complete_blocks
            ):
                skip_blks = len(prev.complete_blocks)
        raw_out.extend(b for b in row_slice[skip_blks:] if b != -1)
        if key is not None:
            comp_cnt = total_tok // seq_size_per_block
            comp = tuple(row_slice[:comp_cnt])
            if comp_cnt > 0 and len(comp) == comp_cnt and all(b != -1 for b in comp):
                updates.append((key, _PrefillExportProgress(seq_size_per_block, total_tok, comp)))
            else:
                updates.append((key, _PrefillExportProgress(seq_size_per_block, 0, ())))
    return list(dict.fromkeys(raw_out)), tuple(updates)


def _extract_export_blocks(attn: Any, seq_size_per_block: int, fallback_block_table: Any = None) -> List[int]:
    return _plan_tag_export(attn, seq_size_per_block, tag_key="default", fallback_block_table=fallback_block_table)[0]


def _drive_cpp_store_writer(model: Any, attn: Any, cache_store_inputs: Any, num_layers: int, attn_by_tag: Optional[Mapping[str, Any]] = None) -> int:
    writer, kv_cache = attn.cache_store_writer, model.kv_cache
    if writer is None or kv_cache is None:
        return 0
    written = 0
    for _l, gs in layer_cache_groups(kv_cache, num_layers):
        for lkv in gs:
            if attn_by_tag is None:
                writer.write(cache_store_inputs, lkv)
            else:
                write_layer_kv_group(writer, lkv, attn, attn_by_tag)
            written += 1
    return written


def _resolve_hook_page_size(model: Any, tag: str) -> int:
    if model.kv_cache is not None and model.kv_cache.get_seq_size_per_block is not None:
        val = model.kv_cache.get_seq_size_per_block(tag or "default")
        if type(val) is int and val > 0:
            return val
    return int(model._page_size)


def proxy_forward_store_hook(model: Any, attn: Any, *, mode: str, fallback_block_table: Any = None, cfg: Optional[Dict[str, Any]] = None) -> bool:
    bridge = model._native_pd_bridge
    if bridge is None or not bridge.enabled or mode != MODE_PREFILL:
        return False
    attn_by_tag = attn if type(attn) is dict else None
    primary = (attn[model._kv_cache_tag] if (model._kv_cache_tag and model._kv_cache_tag in attn) else (attn["full"] if "full" in attn else next(iter(attn.values()), None))) if attn_by_tag is not None else attn
    if primary is None or primary.cache_store_inputs is None:
        return False
    raw_t = cfg_value(cfg, CFG_PD_PUBLICATION_TIMEOUT_MS)
    env_t = os.environ[ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS] if ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS in os.environ else "30000"
    timeout_ms = int(env_t if (raw_t is None or not str(raw_t).strip()) else raw_t)
    _req(timeout_ms > 0, "native TPU PD requires a positive publication timeout", PdSeamError)
    tag, ntags = model._kv_cache_tag or "", model._native_pd_tags
    tracker = bridge._prefill_export_tracker if "_prefill_export_tracker" in dir(bridge) else None
    pending_updates: List[Tuple[Tuple[int, str, int], _PrefillExportProgress]] = []
    if bool(ntags) and attn_by_tag is not None:
        blocks_by_tag: Dict[str, List[int]] = {}
        for t in ntags:
            if t in attn_by_tag:
                blks, ups = _plan_tag_export(
                    attn_by_tag[t],
                    _resolve_hook_page_size(model, t),
                    tag_key=t,
                    primary_cs=primary.cache_store_inputs,
                    fallback_block_table=fallback_block_table if t == tag else None,
                    tracker=tracker,
                )
                blocks_by_tag[t] = blks
                pending_updates.extend(ups)
        blocks_arg: Any = blocks_by_tag
    else:
        blocks_list, ups = _plan_tag_export(
            primary,
            _resolve_hook_page_size(model, tag),
            tag_key=tag or "default",
            primary_cs=primary.cache_store_inputs,
            fallback_block_table=fallback_block_table,
            tracker=tracker,
        )
        pending_updates.extend(ups)
        blocks_arg = blocks_list
    exp_cnt = sum(len(v) for v in blocks_arg.values()) if type(blocks_arg) is dict else len(blocks_arg)
    layer_pub, writer, pub_set, written_list, on_staged = pd_native_layer_publish_enabled(cfg), primary.cache_store_writer, set(), [], None
    if layer_pub:
        _req(writer is not None and model.kv_cache is not None, "native TPU PD layer publish requires cache_store_writer and kv_cache", PdSeamError)
        lg_map = dict(layer_cache_groups(model.kv_cache, model.kv_cache.layer_count))
        def _pub(lid: int) -> None:
            if lid not in pub_set:
                pub_set.add(lid)
                for lkv in lg_map[lid]:
                    write_layer_kv_group(writer, lkv, primary, attn_by_tag)
                written_list.append(len(lg_map[lid]))
        if not (type(blocks_arg) is dict and len(blocks_arg) > 1):
            on_staged = _pub
    pd_spec = resolve_native_pd_layers(model)
    if pd_spec.has_layer_args():
        bridge.export_prefill(
            model.kv_cache,
            blocks_arg,
            timeout_ms,
            on_layer_staged=on_staged,
            tag=pd_spec.tag,
            head_dim=pd_spec.head_dim,
            tags=pd_spec.tags,
            layout=pd_spec.layout,
            tag_map=pd_spec.tag_map,
            **({"expected_by_tag": pd_spec.expected_block_bytes} if pd_spec.expected_block_bytes else {}),
        )
    else:
        bridge.export_prefill(model.kv_cache, blocks_arg, timeout_ms, on_layer_staged=on_staged)
    if layer_pub:
        for lid in range(model.kv_cache.layer_count):
            _pub(lid)
        written = sum(written_list)
    else:
        written = _drive_cpp_store_writer(model, primary, primary.cache_store_inputs, model.kv_cache.layer_count, attn_by_tag=attn_by_tag)
    expected = sum(len(g) for _, g in layer_cache_groups(model.kv_cache, model.kv_cache.layer_count))
    _req(expected > 0 and written == expected, f"native TPU PD did not publish every staged KV layer (written={written}, expected={expected})", PdSeamError)
    if tracker is not None and pending_updates:
        tracker.commit(pending_updates)
    print(f"[native-pd] exported_blocks={exp_cnt} layers={written}", flush=True)
    return True
