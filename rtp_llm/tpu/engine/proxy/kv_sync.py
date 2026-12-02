# -*- coding: utf-8 -*-
"""Host CacheStore <-> TPU Worker multi-tag KV & opaque-state sync and PD seam (L2)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from ...protocol import METHOD_KV_READ, METHOD_KV_WRITE, MODE_PREFILL, WorkerClient
from ..config.engine_config import cfg_bool, cfg_value
from .parallel import format_wire_tag, rpa_packed_block_bytes, rpa_packed_shape, run_units, tensor_to_bytes

LAYOUT_MHA, LAYOUT_MLA, LAYOUT_OPAQUE = "mha", "mla", "opaque"
_VALID_LAYOUTS = frozenset({LAYOUT_MHA, LAYOUT_MLA, LAYOUT_OPAQUE})
CFG_CHUNK_MIB, CFG_STREAMS = "pd_native_chunk_mib", "pd_native_streams"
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


def unpack_wire_chunk(entry: LayerViewEntry, chunk: Sequence[int], raw: bytes) -> None:
    n = len(chunk)
    _req(type(raw) is bytes and n > 0, "native TPU PD export returned an invalid byte count")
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
        elif entry.layout == LAYOUT_OPAQUE and entry.scale_block_bytes == 0 and len(raw) % n == 0 and 0 < (wbb := len(raw) // n) < entry.kv_wire_block_bytes:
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
    return _bounded_int_cfg(cfg, CFG_STREAMS, 1, 16)


class NativePdBridge:
    """Thin Host-CacheStore <-> TPU-Worker RPC sync adapter for paged KV and opaque state."""

    supports_async = True

    def __init__(self, worker_addr, *, client=None):
        self._worker_addr, self._client, self._lock, self._poisoned = worker_addr, client, threading.RLock(), None
        self.enabled, self.role, self.tp_rank = False, None, 0
        self.tp_size = self.cp_size = self.dp_size = self.ep_size = self.pp_size = self.world_size = 1
        self.prefill_parallel_mode = self.decode_parallel_mode = "single"

    def configure(self, model, role):
        from .parallel import configure_bridge
        configure_bridge(self, model, role)

    def _check_healthy(self):
        _req(self._poisoned is None, f"native TPU PD import failed; restart the worker and engine before reuse: {self._poisoned}")

    def _connection(self):
        if self._client is None:
            self._client = WorkerClient(*self._worker_addr)
        return self._client

    def _new_stream_client(self):
        return WorkerClient(*self._worker_addr)

    def _locked(self, fn):
        with self._lock:
            self._check_healthy()
            return fn(self._connection())

    def health(self):
        with self._lock:
            return self._connection().health()

    def forward(self, payload):
        return self._locked(lambda c: c.forward(payload))

    def forward_submit(self, inputs, client_window=None, timeout=None):
        kw = {k: v for k, v in (("client_window", client_window), ("timeout", timeout)) if v is not None}
        return self._locked(lambda c: c.forward_submit(inputs, **kw))

    def forward_fetch(self, handle, block=True, timeout_ms=None, timeout=None):
        kw = {k: v for k, v in (("timeout_ms", timeout_ms), ("timeout", timeout)) if v is not None}
        return self._locked(lambda c: c.forward_fetch(handle, block=block, **kw))

    def forward_reset(self, timeout=None):
        kw = {"timeout": timeout} if timeout is not None else {}
        return self._locked(lambda c: c.send_request("forward_reset", **kw))

    def send_request(self, method, params=None, timeout=None):
        kw = {k: v for k, v in (("params", params), ("timeout", timeout)) if v is not None}
        return self._locked(lambda c: c.send_request(method, **kw))

    def mtp_propose(self, inputs):
        return self._locked(lambda c: c.mtp_propose(inputs))

    def mtp_commit(self, inputs):
        return self._locked(lambda c: c.mtp_commit(inputs))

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

    def copy_blocks(self, source, target):
        with self._lock:
            self._check_healthy()
            try:
                res = self._connection().kv_copy(source, target)
                _req(type(res) is dict and res.get("copied_blocks") == len(source) and res.get("completed") is True, "worker did not acknowledge completed KV copy")
            except Exception as exc:
                self._poisoned = str(exc)[:1024]
                raise

    @staticmethod
    def _remaining(deadline: float) -> float:
        _req((rem := deadline - time.monotonic()) > 0, "native TPU PD staging deadline exceeded", TimeoutError)
        return rem

    @staticmethod
    def _layers(kv_cache, tag=None, head_dim=None, *, layout=None):
        p = resolve_group_layers(kv_cache, tag=tag, head_dim=head_dim, layout=layout)
        return p.tag, [(e.layer_id, e.kv_tensor) for e in p.entries]

    def _wire_tag_for(self, plan, entry, *, tag_map=None):
        mapped = tag_map.get(plan.tag, plan.tag) if tag_map else plan.tag
        return format_wire_tag(mapped if (plan.explicit_tag or mapped != plan.tag) else None, tp_rank=self.tp_rank, tp_size=self.tp_size, scale_block_bytes=entry.scale_block_bytes)

    @staticmethod
    def validate_expected_block_bytes(plans, expected_by_tag, *, tag_map=None):
        for plan in (plans if expected_by_tag else ()):
            wt = tag_map.get(plan.tag, plan.tag) if tag_map else plan.tag
            if (exp := expected_by_tag.get(wt)) is not None:
                for e in plan.entries:
                    _req(e.total_wire_block_bytes == int(exp), f"native TPU PD block byte mismatch for tag {plan.tag!r} (worker={wt!r}, layer={e.layer_id}): host={e.total_wire_block_bytes} vs worker={int(exp)}")

    def _run_io(self, *, allowed_roles: Tuple[str, ...], timeout_ms: float, plans_fn, blocks_for, chunk_fn, tag_map, on_staged, poison_on_err: bool, log_prefix: str):
        role_ok = self.role in allowed_roles and (self.enabled or self.role == "PDFUSION")
        _req(role_ok, f"native TPU PD requires a configured {'/'.join(allowed_roles)} bridge")
        started, deadline = time.monotonic(), time.monotonic() + timeout_ms / 1000.0
        with self._lock:
            self._check_healthy()
            try:
                plans, cmib, streams, units, tb, tl, fresh, flock = plans_fn(), _chunk_mib(), _stream_count(), [], 0, 0, [], threading.Lock()
                for p in plans:
                    nb = normalize_blocks(blocks_for(p), p.capacity)
                    tb, tl = tb + len(nb), tl + len(p.entries)
                    units.extend((p, e, chunk_blocks(nb, cmib, e.total_wire_block_bytes)) for e in p.entries)

                def _cfor(i: int):
                    if i == 0:
                        return self._connection()
                    c = self._new_stream_client()
                    with flock:
                        fresh.append(c)
                    return c

                def _handle(client, unit):
                    plan, entry, chunks = unit
                    wtag = self._wire_tag_for(plan, entry, tag_map=tag_map)
                    ub = sum(chunk_fn(client, entry, ch, wtag, deadline) for ch in chunks)
                    if on_staged is not None:
                        on_staged(entry.layer_id)
                    return ub, len(chunks)

                try:
                    res = run_units(units, stream_count=streams, client_for=_cfor, handle=_handle)
                finally:
                    for c in fresh:
                        c.close()
                moved, rpcs, el = sum(r[0] for r in res), sum(r[1] for r in res), time.monotonic() - started
                self._remaining(deadline)
                print(f"[native-pd] {log_prefix}={tb} layers={tl} bytes={moved} rpcs={rpcs} wall_s={el:.3f} rate_MiB_s={moved / el / 1048576.0 if moved and el > 0 else 0.0:.1f}", flush=True)
            except Exception as exc:
                if poison_on_err:
                    self._poisoned = str(exc)[:1024]
                raise

    def _read_chunk(self, c: Any, e: LayerViewEntry, ch: List[int], wtag: Optional[str], dl: float) -> int:
        params: Dict[str, Any] = {"blocks": ch, "layers": [e.layer_id]}
        if wtag is not None:
            params["tag"] = wtag
        raw = c.send_request(METHOD_KV_READ, params, timeout=self._remaining(dl))
        unpack_wire_chunk(e, ch, raw)
        return len(raw)

    def export_prefill(self, kv_cache, blocks, timeout_ms, on_layer_staged=None, tag=None, head_dim=None, *, tags=None, layout=None, tag_map=None):
        bmap = type(blocks) is dict
        def _plans():
            ps = resolve_transfer_plans(kv_cache, tag=tag, head_dim=head_dim, tags=list(blocks.keys()) if (bmap and tags is None and tag is None) else tags, layout=layout)
            _req(not (bmap and (set(blocks) - {p.tag for p in ps})), "native TPU PD export contains an unknown cache group")
            return ps
        self._run_io(allowed_roles=("PREFILL",), timeout_ms=timeout_ms, plans_fn=_plans, blocks_for=lambda p: blocks.get(p.tag, []) if bmap else blocks, chunk_fn=self._read_chunk, tag_map=tag_map, on_staged=on_layer_staged, poison_on_err=False, log_prefix="export end blocks")

    def export_local_cache(self, kv_cache, request_id, blocks_by_tag, timeout_ms, tag=None, head_dim=None, *, tags=None, layout=None, tag_map=None):
        """Export completed TPU HBM blocks into host staging buffers before Memory/Disk admission."""
        def _plans():
            ps = resolve_transfer_plans(kv_cache, tag=tag, head_dim=head_dim, tags=list(blocks_by_tag.keys()) if (tags is None and tag is None) else tags, layout=layout)
            allowed = {p.tag for p in ps}
            _req(not ((tag is None or tags is not None) and (set(blocks_by_tag) - allowed)), "native TPU PD local-cache export contains an unknown cache group")
            _req(not (tag is not None and tags is None and (allowed - set(blocks_by_tag))), "native TPU PD local-cache export missing requested cache group")
            return ps
        self._run_io(allowed_roles=("PREFILL", "DECODE", "PDFUSION"), timeout_ms=timeout_ms, plans_fn=_plans, blocks_for=lambda p: blocks_by_tag.get(p.tag, []), chunk_fn=self._read_chunk, tag_map=tag_map, on_staged=None, poison_on_err=False, log_prefix=f"request={request_id} exported_local_blocks")

    def import_loaded(self, kv_cache, request_id, blocks_by_tag, timeout_ms, tag=None, head_dim=None, *, tags=None, layout=None, tag_map=None):
        def _plans():
            ps = resolve_transfer_plans(kv_cache, tag=tag, head_dim=head_dim, tags=tags, layout=layout)
            allowed = {p.tag for p in ps}
            _req(not ((tag is None or tags is not None) and (set(blocks_by_tag) - allowed)), "native TPU PD import contains an unknown cache group")
            _req(not (tag is not None and tags is None and (allowed - set(blocks_by_tag))), "native TPU PD import missing requested cache group")
            return ps
        def _write(c, e, ch, wtag, dl):
            raw = pack_wire_chunk(e, ch)
            params: Dict[str, Any] = {"blocks": ch, "layers": [e.layer_id], "payload": raw, "wait_for_completion": True}
            if wtag is not None:
                params["tag"] = wtag
            res = c.send_request(METHOD_KV_WRITE, params, timeout=self._remaining(dl))
            _req(type(res) is dict and res.get("written") == len(raw) and res.get("completed") is True, "native TPU PD worker did not acknowledge completed KV import")
            return len(raw)
        self._run_io(allowed_roles=("PREFILL", "DECODE", "PDFUSION"), timeout_ms=timeout_ms, plans_fn=_plans, blocks_for=lambda p: blocks_by_tag.get(p.tag, []), chunk_fn=_write, tag_map=tag_map, on_staged=None, poison_on_err=True, log_prefix=f"request={request_id} imported_blocks")


def _host_seq(val: Any) -> Optional[List[Any]]:
    if val is None or type(val) in (list, tuple):
        return None if val is None else list(val)
    raw = val.tolist()
    return list(raw) if type(raw) in (list, tuple) else None


def native_pd_layers_kwargs(model: Any) -> Dict[str, Any]:
    kw: Dict[str, Any] = {}
    ntags, tmap = model._native_pd_tags, model._native_pd_tag_map
    if ntags:
        kw["tags"] = list(ntags)
        if model._kv_cache_head_dim is not None:
            kw["head_dim"] = model._kv_cache_head_dim
    elif model._kv_cache_tag is not None:
        kw.update(tag=model._kv_cache_tag, head_dim=model._kv_cache_head_dim)
    if tmap:
        kw["tag_map"] = dict(tmap)
    layout = model._native_pd_layout
    if layout is None and not ntags and model.config is not None and model.config.attn_config is not None and bool(model.config.attn_config.use_mla):
        layout = LAYOUT_MLA
    return {**kw, "layout": layout} if layout is not None else kw


def resolve_engine_role(role_type: Optional[Any] = None, model: Optional[Any] = None, environ: Optional[Dict[str, str]] = None) -> str:
    if role_type is not None:
        return _norm_role(role_type)
    if model is not None and model.parallelism_config is not None and model.parallelism_config.role_type is not None:
        return _norm_role(model.parallelism_config.role_type)
    return _norm_role(raw) if (raw := (os.environ if environ is None else environ).get(ENV_ROLE_TYPE)) else "PDFUSION"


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


def _extract_export_blocks(attn: Any, seq_size_per_block: int, fallback_block_table: Any = None) -> List[int]:
    inps, prefs, rows = _host_seq(attn.input_lengths) or [], _host_seq(attn.prefix_lengths) or [], _host_seq(attn.kv_cache_block_id) or _host_seq(fallback_block_table) or []
    ctx = len(prefs) or len(inps)
    if ctx == 0:
        return []
    _req(len(inps) >= ctx and len(rows) >= ctx, f"attention inputs shape mismatch: input_lengths={len(inps)} prefix_lengths={len(prefs)} block_rows={len(rows)}", PdSeamError)
    return list(dict.fromkeys(int(b) for i in range(ctx) for b in rows[i][: (int(prefs[i] or 0) + int(inps[i] or 0) + seq_size_per_block - 1) // seq_size_per_block] if int(b) != -1))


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
    timeout_ms = int(os.environ.get(ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS, "30000") if (raw_t is None or not str(raw_t).strip()) else raw_t)
    _req(timeout_ms > 0, "native TPU PD requires a positive publication timeout", PdSeamError)
    tag, ntags = model._kv_cache_tag or "", model._native_pd_tags
    blocks_arg: Any = {t: _extract_export_blocks(attn_by_tag[t], _resolve_hook_page_size(model, t), fallback_block_table if t == tag else None) for t in ntags if t in attn_by_tag} if (bool(ntags) and attn_by_tag is not None) else _extract_export_blocks(primary, _resolve_hook_page_size(model, tag), fallback_block_table)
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
    bridge.export_prefill(model.kv_cache, blocks_arg, timeout_ms, on_layer_staged=on_staged, **native_pd_layers_kwargs(model))
    if layer_pub:
        for lid in range(model.kv_cache.layer_count):
            _pub(lid)
        written = sum(written_list)
    else:
        written = _drive_cpp_store_writer(model, primary, primary.cache_store_inputs, model.kv_cache.layer_count, attn_by_tag=attn_by_tag)
    expected = sum(len(g) for _, g in layer_cache_groups(model.kv_cache, model.kv_cache.layer_count))
    _req(expected > 0 and written == expected, f"native TPU PD did not publish every staged KV layer (written={written}, expected={expected})", PdSeamError)
    print(f"[native-pd] exported_blocks={exp_cnt} layers={written}", flush=True)
    return True
