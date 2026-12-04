# -*- coding: utf-8 -*-
"""Qwen3.5 FullAttn KV pool and GDN per-layer recurrent/conv state containers."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.config import Qwen35Config, rpa_kv_cache_shape
from rtp_llm.tpu.worker.models.qwen35.weights import SpmdStageWeights

class FullAttnKvCache:
    def __init__(self, num_blocks: int, page_tokens: int, num_kv_heads: int, head_dim: int, layer_indices: Sequence[int] = (0,)) -> None:
        self.num_blocks, self.page_tokens = int(num_blocks), int(page_tokens)
        self.num_kv_heads, self.head_dim = int(num_kv_heads), int(head_dim)
        self.layer_indices = tuple(int(l) for l in layer_indices)
        self.pages_per_rank, self.kv_shards, self.tp_size, self.layout = int(num_blocks), 1, 1, "replicated"
        self.shape = rpa_kv_cache_shape(self.num_blocks, self.page_tokens, self.num_kv_heads, self.head_dim)

    def state_summary(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape), "kv_bits": 16, "num_blocks": self.num_blocks, "page_tokens": self.page_tokens,
            "pages_per_rank": self.pages_per_rank, "kv_shards": self.kv_shards, "tp_size": self.tp_size, "layout": self.layout,
        }


class SpmdKvPool:
    def __init__(
        self, layers_or_stacked: Any, *, num_blocks: int, pages_per_rank: int, page_tokens: int,
        kv_shards: int, tp_size: int, layer_indices: Sequence[int], layout: str,
        prefill_mesh: Any, decode_mesh: Any, prefill_spec: Any, decode_spec: Any,
        local_shape: Tuple[int, ...], num_kv_heads: int = 1, head_dim: int = 128,
    ) -> None:
        if layers_or_stacked is None:
            self._layers: List[Any] = []
        elif type(layers_or_stacked) in (list, tuple):
            self._layers = list(layers_or_stacked)
        else:
            self._layers = [layers_or_stacked[i] for i in range(len(layer_indices))]
        self.num_blocks, self.pages_per_rank, self.page_tokens = int(num_blocks), int(pages_per_rank), int(page_tokens)
        self.kv_shards, self.tp_size, self.layout = int(kv_shards), int(tp_size), str(layout)
        self.layer_indices = tuple(int(l) for l in layer_indices)
        self.prefill_mesh, self.decode_mesh = prefill_mesh, decode_mesh
        self.prefill_spec, self.decode_spec = prefill_spec, decode_spec
        self.local_shape = tuple(int(d) for d in local_shape)
        self.num_kv_heads, self.head_dim = int(num_kv_heads), int(head_dim)
        self._io_lock = threading.RLock()

    def replace_layer(self, idx: int, arr: Any) -> None:
        self._layers[int(idx)] = arr

    def layer_for_mesh(self, idx: int, *, is_prefill: bool) -> Any:
        arr = self._layers[int(idx)]
        mesh, spec = (self.prefill_mesh, self.prefill_spec) if is_prefill else (self.decode_mesh, self.decode_spec)
        if mesh is None or (str(arr.sharding.mesh.axis_names) == str(mesh.axis_names) and arr.sharding.mesh == mesh):
            return arr
        return rt_mesh.zero_copy_mesh_alias(arr, mesh, tuple(spec))

    def for_mesh(self, *, is_prefill: bool) -> Any:
        return tuple(self.layer_for_mesh(i, is_prefill=is_prefill) for i in range(len(self._layers)))

    @property
    def layers(self) -> Tuple[Any, ...]:
        return tuple(self._layers)

    def state_summary(self) -> Dict[str, Any]:
        return {
            "shape": list(self.local_shape), "kv_bits": 16, "num_blocks": self.num_blocks, "page_tokens": self.page_tokens,
            "pages_per_rank": self.pages_per_rank, "kv_shards": self.kv_shards, "tp_size": self.tp_size, "layout": self.layout,
        }


def build_spmd_kv_pool(cfg: Qwen35Config, num_blocks: int, page_tokens: int, layer_indices: Sequence[int], weights: SpmdStageWeights) -> SpmdKvPool:
    _, _, jnp = w_sb.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    mc = weights.mode_cfg
    kv_sh = max(1, int(mc.decode_dp_size if mc.uses_dp else mc.prefill_cp_size)) if (mc.uses_dp or mc.uses_cp) else 1
    if num_blocks % kv_sh != 0:
        raise ValueError(f"KV pool num_blocks={num_blocks} % kv_shards={kv_sh} != 0")
    ppr, tp = num_blocks // kv_sh, max(1, int(mc.prefill_tp_size), int(mc.decode_tp_size))
    nkv_loc = max(1, cfg.num_key_value_heads // tp) if cfg.num_key_value_heads >= tp else 1
    loc = rpa_kv_cache_shape(ppr, page_tokens, nkv_loc, cfg.head_dim)
    layout = "page_sharded" if kv_sh > 1 else ("head_sharded" if tp > 1 else "replicated")
    common = dict(
        num_blocks=num_blocks, pages_per_rank=ppr, page_tokens=page_tokens, kv_shards=kv_sh, tp_size=tp,
        layer_indices=layer_indices, layout=layout, prefill_mesh=weights.prefill_mesh, decode_mesh=weights.decode_mesh,
        local_shape=loc, num_kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
    )
    if not layer_indices:
        return SpmdKvPool(None, prefill_spec=P(), decode_spec=P(), **dict(common, layer_indices=()))
    tp_m = tp if tp > 1 and "tp" in weights.decode_mesh.axis_names else 1
    dp_d = "dp" if (kv_sh > 1 and "dp" in weights.decode_mesh.axis_names and int(weights.decode_mesh.shape["dp"]) == kv_sh) else None
    cp_p = (
        "cp" if (kv_sh > 1 and "cp" in weights.prefill_mesh.axis_names and int(weights.prefill_mesh.shape["cp"]) == kv_sh)
        else ("dp" if (dp_d is not None and "dp" in weights.prefill_mesh.axis_names and int(weights.prefill_mesh.shape["dp"]) == kv_sh) else None)
    )
    tp_a = "tp" if tp_m > 1 else None
    def _trim_ps(axes: Sequence[Optional[str]]) -> Any:
        sp = list(axes)
        while sp and sp[-1] is None:
            sp.pop()
        return P(*sp)
    dec_s, pre_s = _trim_ps((dp_d, None, tp_a)), _trim_ps((cp_p, None, tp_a))
    layers = [
        rt_mesh.shard_array(jnp.zeros((ppr * kv_sh, loc[1], loc[2] * tp_m, loc[3], loc[4]), jnp.bfloat16), weights.decode_mesh, tuple(dec_s))
        for _ in layer_indices
    ]
    return SpmdKvPool(layers, prefill_spec=pre_s, decode_spec=dec_s, **common)


@dataclass
class GdnStackStates:
    _is_spmd_stacked: bool = field(default=False, init=False, repr=False, compare=False)
    num_seqs: int
    num_layers: int
    conv: List[Any] = field(default_factory=list)
    recurrent: List[Any] = field(default_factory=list)

    @classmethod
    def fresh(cls, num_seqs: int, num_layers: int) -> "GdnStackStates":
        return cls(int(num_seqs), int(num_layers), [None] * int(num_layers), [None] * int(num_layers))

    def validate(self) -> None:
        if len(self.conv) != self.num_layers or len(self.recurrent) != self.num_layers:
            raise ValueError(f"GdnStackStates length mismatch vs num_layers={self.num_layers}")


class SpmdGdnPool(NamedTuple):
    conv: Tuple[Any, ...]
    rec: Tuple[Any, ...]
    conv_hist: Tuple[Any, ...]
    rec_hist: Tuple[Any, ...]


class GdnPoolResidentOut:
    _is_spmd_stacked: bool = False
    _is_gdn_pool_resident: bool = True

    def __init__(self, num_seqs: int, num_layers: int, pool: SpmdGdnPool, slots: Sequence[int]) -> None:
        self.num_seqs = int(num_seqs)
        self.num_layers = int(num_layers)
        self.pool = pool
        self.slots = tuple(int(s) for s in slots)


class _PoolSlotView:
    def __init__(self, holder: Any, key: Any, kind: str, nl: int) -> None:
        self._h, self._k, self._kind, self._nl = holder, key, kind, int(nl)

    def __len__(self) -> int:
        return self._nl

    def __getitem__(self, li: int) -> Any:
        idx = int(li) + (self._nl if int(li) < 0 else 0)
        if idx < 0 or idx >= self._nl:
            raise IndexError(idx)
        return self._h._read_pool_layer_slice(self._k, idx, self._kind)


def resolve_gdn_pool_slots(dp_size: int = 1, min_slots: int = 0) -> int:
    dp = max(1, int(dp_size))
    env_raw = os.environ["RTP_LLM_TPU_GDN_SLOTS"] if "RTP_LLM_TPU_GDN_SLOTS" in os.environ else ""
    env_s = int(env_raw) if env_raw.strip() else 128
    base = max(128, env_s, int(min_slots))
    return (-(-base // dp)) * dp


def _idx_rows(arr: Any, li: int, rows: Tuple[int, ...]) -> Any:
    if arr is None:
        return None
    import numpy as np
    return arr[int(li)][: len(rows)] if rows == tuple(range(len(rows))) else arr[int(li)][np.asarray(rows, np.int32)]


class _LazyView:
    def __init__(self, p: Any, k: str) -> None:
        self._p, self._k = p, k

    def __len__(self) -> int:
        return self._p.num_layers

    def __getitem__(self, li: int) -> Any:
        return _idx_rows(self._p.conv_stack if self._k == "c" else self._p.rec_stack, li, self._p.rows)


class StackedGdnStates:
    _is_spmd_stacked: bool = True

    def __init__(self, num_seqs: int, num_layers: int, conv_stack: Any, rec_stack: Any, n_phys: int, rows: Sequence[int], dp_size: int = 1) -> None:
        self.num_seqs, self.num_layers = int(num_seqs), int(num_layers)
        self.conv_stack, self.rec_stack, self.n_phys_layers = conv_stack, rec_stack, int(n_phys)
        self.rows, self.dp_size = tuple(int(r) for r in rows), int(dp_size)

    @property
    def conv(self) -> _LazyView:
        return _LazyView(self, "c")

    @property
    def recurrent(self) -> _LazyView:
        return _LazyView(self, "r")


class _RowLazyView:
    def __init__(self, parent: Any, row_idx: int, num_layers: int, k: str) -> None:
        self._p, self._row_idx, self._nl, self._k = parent, int(row_idx), int(num_layers), k

    def __len__(self) -> int:
        return self._nl

    def __getitem__(self, li: int) -> Any:
        idx = int(li) + (self._nl if int(li) < 0 else 0)
        if idx < 0 or idx >= self._nl:
            raise IndexError(idx)
        stack = self._p.conv_stack if self._k == "c" else self._p.rec_stack
        if stack is None:
            return None
        r = self._p.rows[self._row_idx]
        return stack[idx][r : r + 1]


class LazyGdnRow:
    _is_lazy_gdn_row: bool = True
    _is_spmd_stacked: bool = False

    def __init__(self, parent: Any, row_idx: int, num_layers: int) -> None:
        self.parent, self.row_idx, self.num_layers = parent, int(row_idx), int(num_layers)

    @property
    def conv(self) -> _RowLazyView:
        return _RowLazyView(self.parent, self.row_idx, self.num_layers, "c")

    @property
    def recurrent(self) -> _RowLazyView:
        return _RowLazyView(self.parent, self.row_idx, self.num_layers, "r")


class LazyGdnBatch:
    _is_spmd_stacked: bool = False

    def __init__(self, parent: Optional[StackedGdnStates], rows: Sequence[int], num_layers: int, raw_pair: Any = None) -> None:
        self.parent, self.rows, self.num_layers, self.raw_pair, self.num_seqs = parent, tuple(int(r) for r in rows), int(num_layers), raw_pair, len(rows)

    @property
    def conv(self) -> List[Any]:
        return self.raw_pair[0] if self.raw_pair is not None else [_idx_rows(self.parent.conv_stack, i, self.rows) for i in range(self.num_layers)]

    @property
    def recurrent(self) -> List[Any]:
        return self.raw_pair[1] if self.raw_pair is not None else [_idx_rows(self.parent.rec_stack, i, self.rows) for i in range(self.num_layers)]


class LazyGdnIncoming:
    _is_spmd_stacked: bool = False
    _is_lazy_gdn_incoming: bool = True

    def __init__(self, rows: Sequence[Optional[Any]], num_layers: int, concat: Any = None, zeros: Any = None) -> None:
        self.lazy_rows, self.num_seqs, self.num_layers = list(rows), len(rows), int(num_layers)
        self._concat, self._zeros, self._mat_cache = concat, zeros, None

    def _mat(self) -> GdnStackStates:
        if self._mat_cache is None:
            self._mat_cache = assemble_from_lazy_rows(self.lazy_rows, self.num_layers, self._concat, self._zeros)
        return self._mat_cache

    @property
    def conv(self) -> List[Any]:
        return self._mat().conv

    @property
    def recurrent(self) -> List[Any]:
        return self._mat().recurrent


def assemble_from_lazy_rows(rows: Sequence[Optional[Any]], num_layers: int, concat: Any = None, zeros: Any = None) -> GdnStackStates:
    import numpy as np

    jax_mod, _, jnp = w_sb.require_worker_jax()
    out = GdnStackStates.fresh(len(rows), num_layers)
    if rows and rows[0] is not None and type(rows[0]) is LazyGdnRow and rows[0].parent is not None and all(r is not None and type(r) is LazyGdnRow and r.parent is rows[0].parent for r in rows):
        p = rows[0].parent
        sel, ident_n = tuple(int(p.rows[r.row_idx]) for r in rows), tuple(range(len(rows)))
        for dst, stack in ((out.conv, p.conv_stack), (out.recurrent, p.rec_stack)):
            if stack is None:
                continue
            for li in range(num_layers):
                arr = stack[li]
                n_p = int(arr.shape[0])
                if len(sel) == n_p and sel == ident_n:
                    dst[li] = arr
                else:
                    sh = arr.sharding if "sharding" in dir(arr) else None
                    out_sh, ash = _strip_axis0_sharding(sh), tuple(int(d) for d in arr.shape)
                    if len(sel) == 1 and n_p > 1:
                        dst[li] = _cached_row_slice_fn(jax_mod, ash, arr.dtype, out_sh)(arr, jnp.int32(sel[0]))
                    elif len(sel) < n_p and sel == ident_n:
                        dst[li] = _cached_head_slice_fn(jax_mod, ash, arr.dtype, out_sh, len(sel))(arr)
                    else:
                        sh_rep = rt_mesh.make_sharding(sh.mesh, ()) if (sh is not None and "mesh" in dir(sh)) else None
                        dst[li] = _cached_gather_bucket_fn(jax_mod, ash, arr.dtype, out_sh, ix_len=len(sel), in_sh=sh)(arr, _cached_row_idx_arr(jax_mod, sel, sh_rep))
        return out
    cat, zf = concat, (zeros or jnp.zeros)
    for li in range(num_layers):
        for dst, items in ((out.conv, [None if r is None else r.conv[li] for r in rows]), (out.recurrent, [None if r is None else r.recurrent[li] for r in rows])):
            if (ref := next((x for x in items if x is not None), None)) is None:
                continue
            if len(items) == 1:
                dst[li] = ref
            elif all(x is None or rt_mesh._is_host_array(x) for x in items) and cat is None:
                dst[li] = np.concatenate([(np.asarray(x) if x is not None else np.zeros(ref.shape, ref.dtype)) for x in items], axis=0)
            elif cat is not None:
                dst[li] = cat([x if x is not None else zf(ref.shape, ref.dtype) for x in items], axis=0)
            else:
                dev_ref = next((x for x in items if x is not None and not rt_mesh._is_host_array(x)), ref)
                out_sh = _strip_axis0_sharding(dev_ref.sharding if "sharding" in dir(dev_ref) else None)
                mask = tuple(x is not None for x in items)
                pres = tuple(x if not rt_mesh._is_host_array(x) else jnp.asarray(x) for x in items if x is not None)
                in_sh_keys = tuple(_sharding_cache_key(x.sharding) if "sharding" in dir(x) else None for x in pres)
                dst[li] = _cached_cat_rows_fn(jax_mod, jnp, mask, tuple(int(d) for d in ref.shape), ref.dtype, out_sh, in_sh_keys)(pres)
    return out


_GDN_JIT_CACHE_MAX = 256
_GDN_ZERO_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_SCATTER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_PAD_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_PAD_SCATTER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_ROW_SLICE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_HEAD_SLICE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_ROW_IDX_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_CAT_ROWS_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_META_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_BOOL_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_GATHER_BUCKET_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_GATHER_MERGE_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_DECODE_GATHER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_ADMIT_HOST_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_ADMIT_STACK_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_POOL_READ_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _cached_gather_to_bucket_fn(
    jax: Any, jnp: Any, src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...], dtype: Any, dst_sh: Any, src_sh: Any = None
) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(dst_sh), _sharding_cache_key(src_sh), src_shape, dst_shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_GATHER_BUCKET_JIT_CACHE[key] if key in _GDN_GATHER_BUCKET_JIT_CACHE else None) is None:
        bcast = (slice(None),) + (None,) * (len(src_shape) - 1)
        fn = jax.jit(lambda src, ix, keep: jnp.where(keep[bcast], (src if src.dtype == dtype else src.astype(dtype))[ix], jnp.zeros((), dtype)), out_shardings=dst_sh)
        _cache_put(_GDN_GATHER_BUCKET_JIT_CACHE, key, fn)
    return fn


def _cached_gather_merge_fn(
    jax: Any, jnp: Any, src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...], dtype: Any, dst_sh: Any, src_sh: Any = None
) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(dst_sh), _sharding_cache_key(src_sh), src_shape, dst_shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_GATHER_MERGE_JIT_CACHE[key] if key in _GDN_GATHER_MERGE_JIT_CACHE else None) is None:
        bcast = (slice(None),) + (None,) * (len(src_shape) - 1)
        fn = jax.jit(lambda acc, src, ix, keep: jnp.where(keep[bcast], (src if src.dtype == dtype else src.astype(dtype))[ix], acc), out_shardings=dst_sh)
        _cache_put(_GDN_GATHER_MERGE_JIT_CACHE, key, fn)
    return fn


def _strip_axis0_sharding(sh: Any) -> Any:
    if sh is not None and "mesh" in dir(sh) and "spec" in dir(sh) and len(sh.spec) > 0 and sh.spec[0] is not None:
        return rt_mesh.make_sharding(sh.mesh, (None, *tuple(sh.spec[1:])))
    return sh


def _cached_head_slice_fn(jax: Any, shape: Tuple[int, ...], dtype: Any, sh: Any, m: int) -> Any:
    _, _, jnp = w_sb.require_worker_jax()
    key = (id(jax), _sharding_cache_key(sh), shape, str(jnp.dtype(dtype)), int(m))
    if (fn := _GDN_HEAD_SLICE_CACHE[key] if key in _GDN_HEAD_SLICE_CACHE else None) is None:
        fn = jax.jit(lambda a, k=int(m): a[:k], out_shardings=sh)
        _cache_put(_GDN_HEAD_SLICE_CACHE, key, fn)
    return fn


def _cached_row_idx_arr(jax: Any, sel: Tuple[int, ...], sh_rep: Any) -> Any:
    key = (id(jax), _sharding_cache_key(sh_rep), sel)
    if (arr := _GDN_ROW_IDX_CACHE[key] if key in _GDN_ROW_IDX_CACHE else None) is None:
        import numpy as np
        arr = _place_rep(jax, np.asarray(sel, np.int32), sh_rep)
        _cache_put(_GDN_ROW_IDX_CACHE, key, arr)
    return arr


def _cached_cat_rows_fn(jax: Any, jnp: Any, present_mask: Tuple[bool, ...], ref_shape: Tuple[int, ...], dtype: Any, out_sh: Any, in_sh_keys: Tuple[Any, ...]) -> Any:
    key = (id(jax), id(jnp), present_mask, ref_shape, str(jnp.dtype(dtype)), _sharding_cache_key(out_sh), in_sh_keys)
    if (fn := _GDN_CAT_ROWS_CACHE[key] if key in _GDN_CAT_ROWS_CACHE else None) is None:
        def _cat_fn(xs: Tuple[Any, ...], pm: Tuple[bool, ...] = present_mask, sh: Tuple[int, ...] = ref_shape, dt: Any = dtype) -> Any:
            it = iter(xs)
            return jnp.concatenate([next(it) if flag else jnp.zeros(sh, dt) for flag in pm], axis=0)
        fn = jax.jit(_cat_fn, out_shardings=out_sh)
        _cache_put(_GDN_CAT_ROWS_CACHE, key, fn)
    return fn


def _sharding_cache_key(sh: Any) -> Any:
    if sh is None:
        return None
    if "mesh" in dir(sh) and "spec" in dir(sh):
        sp = list(sh.spec)
        while sp and sp[-1] is None:
            sp.pop()
        return (id(sh.mesh), tuple(sp))
    try:
        hash(sh)
        return sh
    except TypeError:
        return id(sh)


def _cache_put(cache: Dict[Tuple[Any, ...], Any], key: Tuple[Any, ...], fn: Any) -> None:
    if len(cache) >= _GDN_JIT_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = fn


def _cached_zero_fn(jax: Any, jnp: Any, shape: Tuple[int, ...], dtype: Any, sh: Any) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(sh), shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_ZERO_JIT_CACHE[key] if key in _GDN_ZERO_JIT_CACHE else None) is None:
        fn = jax.jit(lambda s=shape, dt=dtype: jnp.zeros(s, dt), out_shardings=sh)
        _cache_put(_GDN_ZERO_JIT_CACHE, key, fn)
    return fn


def _cached_scatter_fn(jax: Any, jnp: Any, shape: Tuple[int, ...], dtype: Any, sh: Any, val_sh: Any = None) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(sh), _sharding_cache_key(val_sh), shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_SCATTER_JIT_CACHE[key] if key in _GDN_SCATTER_JIT_CACHE else None) is None:
        fn = jax.jit(lambda idx, val, s=shape, dt=dtype: jnp.zeros(s, dt).at[idx].set(val if val.dtype == dt else val.astype(dt), mode="drop"), out_shardings=sh)
        _cache_put(_GDN_SCATTER_JIT_CACHE, key, fn)
    return fn


def _cached_pad_scatter_fn(jax: Any, jnp: Any, src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...], dtype: Any, sh: Any, val_sh: Any = None) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(sh), _sharding_cache_key(val_sh), src_shape, dst_shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_PAD_SCATTER_JIT_CACHE[key] if key in _GDN_PAD_SCATTER_JIT_CACHE else None) is None:
        s0, d0 = int(src_shape[0]), int(dst_shape[0])
        pad_w = ((0, max(0, d0 - s0)),) + ((0, 0),) * (len(src_shape) - 1)
        def _fn(idx: Any, val: Any) -> Any:
            va = val if val.dtype == dtype else val.astype(dtype)
            va = jnp.pad(va, pad_w) if s0 < d0 else (va[:d0] if s0 > d0 else va)
            return jnp.zeros(dst_shape, dtype).at[idx].set(va, mode="drop")
        fn = jax.jit(_fn, out_shardings=sh)
        _cache_put(_GDN_PAD_SCATTER_JIT_CACHE, key, fn)
    return fn


def _cached_pad_fn(jax: Any, jnp: Any, src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...], dtype: Any, sh: Any) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(sh), src_shape, dst_shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_PAD_JIT_CACHE[key] if key in _GDN_PAD_JIT_CACHE else None) is None:
        pad_w = ((0, int(dst_shape[0]) - int(src_shape[0])),) + ((0, 0),) * (len(src_shape) - 1)
        fn = jax.jit(lambda a, pw=pad_w, dt=dtype: jnp.pad(a if a.dtype == dt else a.astype(dt), pw), out_shardings=sh)
        _cache_put(_GDN_PAD_JIT_CACHE, key, fn)
    return fn


def _cached_row_slice_fn(jax: Any, shape: Tuple[int, ...], dtype: Any, sh: Any) -> Any:
    _, _, jnp = w_sb.require_worker_jax()
    key = (id(jax), _sharding_cache_key(sh), shape, str(jnp.dtype(dtype)))
    if (fn := _GDN_ROW_SLICE_CACHE[key] if key in _GDN_ROW_SLICE_CACHE else None) is None:
        import jax.lax as lax
        fn = jax.jit(lambda a, r: lax.dynamic_slice_in_dim(a, r, 1, axis=0), out_shardings=sh)
        _cache_put(_GDN_ROW_SLICE_CACHE, key, fn)
    return fn


def _cached_gather_bucket_fn(jax: Any, shape: Tuple[int, ...], dtype: Any, sh: Any, *, ix_len: Optional[int] = None, in_sh: Any = None) -> Any:
    _, _, jnp = w_sb.require_worker_jax()
    key = (id(jax), _sharding_cache_key(sh), _sharding_cache_key(in_sh), shape, str(jnp.dtype(dtype)), ix_len)
    if (fn := _DECODE_GATHER_JIT_CACHE[key] if key in _DECODE_GATHER_JIT_CACHE else None) is None:
        fn = jax.jit(lambda a, ix: a[ix], out_shardings=sh)
        _cache_put(_DECODE_GATHER_JIT_CACHE, key, fn)
    return fn


def extract_gdn_single_row(stacked: StackedGdnStates, row_idx: int, num_layers: int) -> GdnStackStates:
    nl, r = int(num_layers), int(stacked.rows[int(row_idx)])
    out, cs, rs = GdnStackStates.fresh(1, nl), stacked.conv_stack, stacked.rec_stack
    if cs is None and rs is None:
        return out
    jax, _, jnp = w_sb.require_worker_jax()
    r_i32 = jnp.int32(r)
    for li in range(nl):
        for dst, stack in ((out.conv, cs), (out.recurrent, rs)):
            if stack is None:
                continue
            arr = stack[li]
            if int(arr.shape[0]) <= 1:
                dst[li] = arr
            else:
                sh = arr.sharding if "sharding" in dir(arr) else None
                dst[li] = _cached_row_slice_fn(jax, tuple(int(d) for d in arr.shape), arr.dtype, _strip_axis0_sharding(sh))(arr, r_i32)
    return out


def _place_rep(jax: Any, arr: Any, sh_rep: Any, *, np_dtype: Any = None) -> Any:
    if rt_mesh._is_host_array(arr):
        import numpy as np

        ha = np.asarray(arr, np_dtype) if np_dtype is not None else np.asarray(arr)
        if rt_mesh.is_sharding_target(sh_rep):
            return rt_mesh.put_host_array_to_global_sharding(jax, ha, ha.shape, sh_rep)
        return jax.device_put(ha, sh_rep) if sh_rep is not None else ha
    if type(arr).__module__.startswith(("jax", "jaxlib")) or "sharding" in dir(arr):
        return arr if (sh_rep is None or arr.sharding == sh_rep) else jax.device_put(arr, sh_rep)
    return jax.device_put(arr, sh_rep) if sh_rep is not None else arr


def _prepare_per_layer_gdn_in(
    gdn_states: Any, n_slots: int, n_layers: int, orig_to_slot: Sequence[int], cfg: Qwen35Config, tp: int, mesh: Any, jax: Any, jnp: Any, *, dp_ax: Optional[str] = None,
) -> Tuple[List[Any], List[Any], Any]:
    sh_rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
    if n_layers <= 0:
        return [], [], _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)()
    cdim, km1 = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    tp_ax = "tp" if (int(tp) > 1 and "tp" in mesh.axis_names) else None
    sh_c, sh_r = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None)), rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None, None))
    c_sh, r_sh = (n_slots, cdim, km1), (n_slots, nvl, dk, dv)
    make_c_sh, make_r_sh, make_h = _cached_zero_fn(jax, jnp, c_sh, jnp.float32, sh_c), _cached_zero_fn(jax, jnp, r_sh, jnp.float32, sh_r), _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)
    if gdn_states is None:
        return [make_c_sh() for _ in range(n_layers)], [make_r_sh() for _ in range(n_layers)], make_h()
    import numpy as np

    has, slots, c_all, r_all, idx_by_key, rep_key = [False] * n_slots, [int(s) for s in orig_to_slot], [], [], {}, _sharding_cache_key(sh_rep)
    if "_is_lazy_gdn_incoming" in dir(gdn_states) and bool(gdn_states._is_lazy_gdn_incoming):
        lazy_rows, groups = gdn_states.lazy_rows, {}
        for i in range(min(len(slots), len(lazy_rows))):
            row, s_dst = lazy_rows[i], slots[i]
            if row is None or not (0 <= s_dst < n_slots):
                continue
            has[s_dst] = True
            pid, cs, rs, s_row = (id(row.parent), row.parent.conv_stack, row.parent.rec_stack, int(row.parent.rows[row.row_idx])) if (type(row) is LazyGdnRow and row.parent is not None) else (id(row), row.conv, row.recurrent, 0)
            groups.setdefault(pid, (cs, rs, []))[2].append((s_dst, s_row))
        if not groups:
            return [make_c_sh() for _ in range(n_layers)], [make_r_sh() for _ in range(n_layers)], make_h()
        last_keep, g_items, ident_ix = make_h(), list(groups.values()), list(range(n_slots))
        for g_idx, (cs, rs, pairs) in enumerate(g_items):
            ix_np, keep_np = np.zeros((n_slots,), np.int32), np.zeros((n_slots,), np.bool_)
            for s_dst, s_row in pairs:
                ix_np[s_dst], keep_np[s_dst] = s_row, True
            mk_g, hk_g = (id(jax), rep_key, "gix", n_slots, tuple(ix_np.tolist())), (id(jax), rep_key, tuple(keep_np.tolist()))
            if (ix_dev := _GDN_META_CACHE[mk_g] if mk_g in _GDN_META_CACHE else None) is None:
                ix_dev = _place_rep(jax, ix_np, sh_rep)
                _cache_put(_GDN_META_CACHE, mk_g, ix_dev)
            if (keep_dev := _GDN_BOOL_CACHE[hk_g] if hk_g in _GDN_BOOL_CACHE else None) is None:
                keep_dev = _place_rep(jax, keep_np, sh_rep)
                _cache_put(_GDN_BOOL_CACHE, hk_g, keep_dev)
            last_keep, all_kept = keep_dev, all(keep_np)
            for li in range(n_layers):
                for dst_l, stack, t_sh, d_sh, m_fn in ((c_all, cs, c_sh, sh_c, make_c_sh), (r_all, rs, r_sh, sh_r, make_r_sh)):
                    if (src := None if stack is None else stack[li]) is None:
                        if g_idx == 0:
                            dst_l.append(m_fn())
                        continue
                    same_m = (not rt_mesh._is_host_array(src)) and ("sharding" in dir(src)) and ("mesh" in dir(src.sharding)) and (src.sharding.mesh == mesh)
                    src_d = src if same_m else _place_rep(jax, src, sh_rep, np_dtype=np.float32)
                    src_sh, s_shape = (src_d.sharding if "sharding" in dir(src_d) else None), tuple(int(d) for d in src_d.shape)
                    if g_idx == 0:
                        dst_l.append(src_d if (int(s_shape[0]) == n_slots and src_sh == d_sh and src_d.dtype == jnp.float32 and ix_np.tolist() == ident_ix and all_kept) else _cached_gather_to_bucket_fn(jax, jnp, s_shape, t_sh, jnp.float32, d_sh, src_sh)(src_d, ix_dev, keep_dev))
                    else:
                        dst_l[li] = _cached_gather_merge_fn(jax, jnp, s_shape, t_sh, jnp.float32, d_sh, src_sh)(dst_l[li], src_d, ix_dev, keep_dev)
        if len(g_items) == 1:
            return c_all, r_all, last_keep
        hk_all = (id(jax), rep_key, tuple(has))
        if (has_arr := _GDN_BOOL_CACHE[hk_all] if hk_all in _GDN_BOOL_CACHE else None) is None:
            has_arr = _place_rep(jax, np.asarray(has, np.bool_), sh_rep)
            _cache_put(_GDN_BOOL_CACHE, hk_all, has_arr)
        return c_all, r_all, has_arr

    def _fill(val: Any, target_sh: Tuple[int, ...], dst_sh: Any, make_sh: Any) -> Any:
        if val is None or not (s_use := slots[: min(len(slots), int(val.shape[0]))]):
            return make_sh()
        m = len(s_use)
        for sl in s_use:
            if 0 <= sl < n_slots:
                has[sl] = True
        ik = tuple(s_use)
        if (idx_rep := idx_by_key[ik] if ik in idx_by_key else None) is None:
            mk = (id(jax), rep_key, n_slots, ik)
            if (idx_rep := _GDN_META_CACHE[mk] if mk in _GDN_META_CACHE else None) is None:
                idx_np = np.full((n_slots,), n_slots, np.int32)
                idx_np[:m] = s_use
                idx_rep = _place_rep(jax, idx_np, sh_rep)
                _cache_put(_GDN_META_CACHE, mk, idx_rep)
            idx_by_key[ik] = idx_rep
        same_m = (not rt_mesh._is_host_array(val)) and ("sharding" in dir(val)) and ("mesh" in dir(val.sharding)) and (val.sharding.mesh == mesh)
        if rt_mesh._is_host_array(val):
            va_src = np.asarray(val[:m], np.float32)
            va_np = va_src if m == n_slots else np.zeros(target_sh, np.float32)
            if m != n_slots:
                va_np[:m] = va_src
            return _cached_scatter_fn(jax, jnp, target_sh, jnp.float32, dst_sh, sh_rep)(idx_rep, _place_rep(jax, va_np, sh_rep))
        va, v_sh = (val, (val.sharding if "sharding" in dir(val) else None)) if same_m else (_place_rep(jax, val, sh_rep, np_dtype=np.float32), sh_rep)
        if int(va.shape[0]) == n_slots:
            if same_m and v_sh == dst_sh and s_use == list(range(n_slots)) and va.dtype == jnp.float32:
                return va
            return _cached_scatter_fn(jax, jnp, target_sh, jnp.float32, dst_sh, v_sh)(idx_rep, va)
        return _cached_pad_scatter_fn(jax, jnp, tuple(int(d) for d in va.shape), target_sh, jnp.float32, dst_sh, v_sh)(idx_rep, va)

    for li in range(n_layers):
        c_all.append(_fill(gdn_states.conv[li], c_sh, sh_c, make_c_sh))
        r_all.append(_fill(gdn_states.recurrent[li], r_sh, sh_r, make_r_sh))
    if not any(has):
        return c_all, r_all, make_h()
    hk = (id(jax), rep_key, tuple(has))
    if (has_arr := _GDN_BOOL_CACHE[hk] if hk in _GDN_BOOL_CACHE else None) is None:
        has_arr = _place_rep(jax, np.asarray(has, np.bool_), sh_rep)
        _cache_put(_GDN_BOOL_CACHE, hk, has_arr)
    return c_all, r_all, has_arr


def _gdn_pool_shardings(
    cfg: Qwen35Config, tp: int, mesh: Any, *, dp_ax: Optional[str] = None
) -> Tuple[Any, Any, Any, Any, Any, Optional[str]]:
    tp_ax = "tp" if (int(tp) > 1 and mesh is not None and "tp" in mesh.axis_names) else None
    sh_c = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None))
    sh_r = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None, None))
    sh_ch = rt_mesh.make_sharding(mesh, (dp_ax, None, tp_ax, None))
    sh_rh = rt_mesh.make_sharding(mesh, (dp_ax, None, tp_ax, None, None))
    sh_rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
    return sh_c, sh_r, sh_ch, sh_rh, sh_rep, tp_ax


def build_spmd_gdn_pool(
    cfg: Qwen35Config, num_layers: int, max_slots: int, tp: int, mesh: Any, jax: Any, jnp: Any,
    *, dp_ax: Optional[str] = None, verify_w: int = 5,
) -> SpmdGdnPool:
    nl = int(num_layers)
    if nl <= 0:
        return SpmdGdnPool((), (), (), ())
    nsl, vw = max(1, int(max_slots)), max(2, int(verify_w))
    cdim, km1 = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    sh_c, sh_r, sh_ch, sh_rh, _, _ = _gdn_pool_shardings(cfg, tp, mesh, dp_ax=dp_ax)
    zc = _cached_zero_fn(jax, jnp, (nsl, cdim, km1), jnp.float32, sh_c)
    zr = _cached_zero_fn(jax, jnp, (nsl, nvl, dk, dv), jnp.float32, sh_r)
    zch = _cached_zero_fn(jax, jnp, (nsl, vw, cdim, km1), jnp.float32, sh_ch)
    zrh = _cached_zero_fn(jax, jnp, (nsl, vw, nvl, dk, dv), jnp.float32, sh_rh)
    conv = tuple(zc() for _ in range(nl))
    rec = tuple(zr() for _ in range(nl))
    conv_hist = tuple(zch() for _ in range(nl))
    rec_hist = tuple(zrh() for _ in range(nl))
    return SpmdGdnPool(conv, rec, conv_hist, rec_hist)


def resolve_gdn_admit_buckets(decode_buckets: Sequence[int], dp_size: int) -> Tuple[int, ...]:
    dp_s = max(1, int(dp_size))
    valid = [int(b) for b in decode_buckets if not (dp_s > 1 and int(b) % dp_s != 0)]
    max_b = max(valid, default=0)
    return () if max_b <= 0 else tuple(sorted({1, *(b for b in (2, 4, 8, 16) if b <= max_b), *valid}))


def _cached_admit_host_fn(
    jax: Any, jnp: Any, n_layers: int, bucket_k: int, sh_c: Any, sh_r: Any
) -> Any:
    key = (id(jax), int(n_layers), int(bucket_k), _sharding_cache_key(sh_c), _sharding_cache_key(sh_r))
    if (fn := _GDN_ADMIT_HOST_CACHE[key] if key in _GDN_ADMIT_HOST_CACHE else None) is None:
        nl = int(n_layers)
        mesh = sh_c.mesh if (sh_c is not None and "mesh" in dir(sh_c)) else None
        if mesh is not None and "spec" in dir(sh_c) and "spec" in dir(sh_r):
            from jax.sharding import PartitionSpec as P

            c_sp, r_sp = sh_c.spec, sh_r.spec
            dp_ax = c_sp[0] if len(c_sp) > 0 else None
            tp_c, tp_r = (c_sp[1] if len(c_sp) > 1 else None), (r_sp[1] if len(r_sp) > 1 else None)
            cs_sp, rs_sp = P(None, None, tp_c, None), P(None, None, tp_r, None, None)

            def _fn(
                c_pool: Tuple[Any, ...], r_pool: Tuple[Any, ...], ix: Any, cs: Any, rs: Any
            ) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
                slots_dp = int(c_pool[0].shape[0])
                if dp_ax is not None:
                    lo = jax.lax.axis_index(dp_ax).astype(jnp.int32) * jnp.int32(slots_dp)
                    loc_ix = ix - lo
                    valid = (ix >= 0) & (loc_ix >= 0) & (loc_ix < jnp.int32(slots_dp))
                else:
                    loc_ix = ix
                    valid = (ix >= 0) & (ix < jnp.int32(slots_dp))
                safe_ix = jnp.where(valid, loc_ix, jnp.int32(slots_dp))
                nc = tuple(c_pool[li].at[safe_ix].set(cs[:, li].astype(c_pool[li].dtype), mode="drop") for li in range(nl))
                nr = tuple(r_pool[li].at[safe_ix].set(rs[:, li].astype(r_pool[li].dtype), mode="drop") for li in range(nl))
                return nc, nr

            in_sp = (tuple(c_sp for _ in range(nl)), tuple(r_sp for _ in range(nl)), P(), cs_sp, rs_sp)
            out_sp = (tuple(c_sp for _ in range(nl)), tuple(r_sp for _ in range(nl)))
            fn = jax.jit(rt_mesh.shard_map_compat(jax, _fn, mesh=mesh, in_specs=in_sp, out_specs=out_sp), donate_argnums=(0, 1))
        else:
            def _fn_rep(c_pool: Tuple[Any, ...], r_pool: Tuple[Any, ...], ix: Any, cs: Any, rs: Any) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
                nc = tuple(c_pool[li].at[ix].set(cs[:, li].astype(c_pool[li].dtype), mode="drop") for li in range(nl))
                nr = tuple(r_pool[li].at[ix].set(rs[:, li].astype(r_pool[li].dtype), mode="drop") for li in range(nl))
                return nc, nr

            out_sh = (tuple(sh_c for _ in range(nl)), tuple(sh_r for _ in range(nl)))
            fn = jax.jit(_fn_rep, donate_argnums=(0, 1), out_shardings=out_sh)
        _cache_put(_GDN_ADMIT_HOST_CACHE, key, fn)
    return fn


def _cached_admit_stack_fn(
    jax: Any, jnp: Any, n_layers: int, src_n0: int, bucket_k: int, sh_c: Any, sh_r: Any, src_c_sh: Any = None, src_r_sh: Any = None
) -> Any:
    key = (id(jax), int(n_layers), int(src_n0), int(bucket_k), _sharding_cache_key(sh_c), _sharding_cache_key(sh_r), _sharding_cache_key(src_c_sh), _sharding_cache_key(src_r_sh))
    if (fn := _GDN_ADMIT_STACK_CACHE[key] if key in _GDN_ADMIT_STACK_CACHE else None) is None:
        nl, sn0 = int(n_layers), max(1, int(src_n0))

        def _fn(
            c_pool: Tuple[Any, ...], r_pool: Tuple[Any, ...], src_c: Tuple[Any, ...], src_r: Tuple[Any, ...], six: Any, dix: Any
        ) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
            safe_s = jnp.clip(six, 0, sn0 - 1)
            nc = tuple(c_pool[li].at[dix].set(src_c[li][safe_s].astype(c_pool[li].dtype), mode="drop") for li in range(nl))
            nr = tuple(r_pool[li].at[dix].set(src_r[li][safe_s].astype(r_pool[li].dtype), mode="drop") for li in range(nl))
            return nc, nr

        out_sh = (tuple(sh_c for _ in range(nl)), tuple(sh_r for _ in range(nl)))
        fn = jax.jit(_fn, donate_argnums=(0, 1), out_shardings=out_sh)
        _cache_put(_GDN_ADMIT_STACK_CACHE, key, fn)
    return fn


def _host_admit_shardings(mesh: Any, sh_c: Any, sh_r: Any) -> Tuple[Any, Any, Any]:
    if mesh is None:
        return None, None, None
    c_sp = tuple(sh_c.spec) if "spec" in dir(sh_c) else ()
    r_sp = tuple(sh_r.spec) if "spec" in dir(sh_r) else ()
    tp_c = c_sp[1] if len(c_sp) > 1 else None
    tp_r = r_sp[1] if len(r_sp) > 1 else None
    return (
        rt_mesh.make_sharding(mesh, ()),
        rt_mesh.make_sharding(mesh, (None, None, tp_c, None)),
        rt_mesh.make_sharding(mesh, (None, None, tp_r, None, None)),
    )


def scatter_gdn_pool_host(
    pool: SpmdGdnPool, slots: Sequence[int], rows: Sequence[Any], cfg: Qwen35Config,
    mesh: Any, jax: Any, jnp: Any, *, bucket_k: int,
) -> SpmdGdnPool:
    nl = len(pool.conv)
    if nl <= 0 or not slots:
        return pool
    import numpy as np

    kb = max(1, int(bucket_k))
    cdim, km1 = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    c_np = np.empty((kb, nl, cdim, km1), np.float32)
    r_np = np.empty((kb, nl, nvl, dk, dv), np.float32)
    ix_np = np.full((kb,), -1, np.int32)
    for j, (sl, row) in enumerate(zip(slots, rows)):
        if j >= kb:
            break
        ix_np[j] = int(sl)
        if row is None:
            c_np[j].fill(0.0)
            r_np[j].fill(0.0)
            continue
        for li in range(nl):
            ca, ra = row.conv[li], row.recurrent[li]
            if ca is not None:
                c_np[j, li] = np.asarray(ca if rt_mesh._is_host_array(ca) else jax.device_get(ca), np.float32).reshape(cdim, km1)
            else:
                c_np[j, li].fill(0.0)
            if ra is not None:
                r_np[j, li] = np.asarray(ra if rt_mesh._is_host_array(ra) else jax.device_get(ra), np.float32).reshape(nvl, dk, dv)
            else:
                r_np[j, li].fill(0.0)
    sh_c, sh_r = pool.conv[0].sharding, pool.rec[0].sharding
    sh_rep, sh_cs, sh_rs = _host_admit_shardings(mesh, sh_c, sh_r)
    fn = _cached_admit_host_fn(jax, jnp, nl, kb, sh_c, sh_r)
    nc, nr = fn(pool.conv, pool.rec, _place_rep(jax, ix_np, sh_rep), _place_rep(jax, c_np, sh_cs), _place_rep(jax, r_np, sh_rs))
    return SpmdGdnPool(nc, nr, pool.conv_hist, pool.rec_hist)


def scatter_gdn_pool_from_stacked(
    pool: SpmdGdnPool, dst_slots: Sequence[int], src_rows: Sequence[int], parent: StackedGdnStates,
    mesh: Any, jax: Any, jnp: Any, *, bucket_k: int,
) -> SpmdGdnPool:
    nl = len(pool.conv)
    if nl <= 0 or not dst_slots or parent.conv_stack is None or parent.rec_stack is None:
        return pool
    import numpy as np

    kb, sn0 = max(1, int(bucket_k)), int(parent.conv_stack[0].shape[0])
    six_np, dix_np = np.zeros((kb,), np.int32), np.full((kb,), -1, np.int32)
    for j, (sr, ds) in enumerate(zip(src_rows, dst_slots)):
        if j >= kb:
            break
        six_np[j], dix_np[j] = int(sr), int(ds)
    sh_rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
    sc_tup = tuple(
        a if (mesh is None or ("sharding" in dir(a) and "mesh" in dir(a.sharding) and a.sharding.mesh == mesh))
        else rt_mesh.zero_copy_mesh_alias(a, mesh, tuple(a.sharding.spec))
        for a in parent.conv_stack[:nl]
    )
    sr_tup = tuple(
        a if (mesh is None or ("sharding" in dir(a) and "mesh" in dir(a.sharding) and a.sharding.mesh == mesh))
        else rt_mesh.zero_copy_mesh_alias(a, mesh, tuple(a.sharding.spec))
        for a in parent.rec_stack[:nl]
    )
    fn = _cached_admit_stack_fn(jax, jnp, nl, sn0, kb, pool.conv[0].sharding, pool.rec[0].sharding, sc_tup[0].sharding, sr_tup[0].sharding)
    nc, nr = fn(pool.conv, pool.rec, sc_tup, sr_tup, _place_rep(jax, six_np, sh_rep), _place_rep(jax, dix_np, sh_rep))
    return SpmdGdnPool(nc, nr, pool.conv_hist, pool.rec_hist)


def _read_bucket_cap(n: int) -> int:
    m = max(1, int(n))
    return 1 << (m - 1).bit_length()


def _cached_read_pool_fn(
    jax: Any, jnp: Any, nl: int, bucket_k: int, sh_c: Any, sh_r: Any, sh_rep: Any
) -> Any:
    key = (id(jax), int(nl), int(bucket_k), _sharding_cache_key(sh_c), _sharding_cache_key(sh_r), _sharding_cache_key(sh_rep))
    if (fn := _GDN_POOL_READ_CACHE[key] if key in _GDN_POOL_READ_CACHE else None) is None:
        def _rfn(c_pool: Tuple[Any, ...], r_pool: Tuple[Any, ...], ix: Any) -> Tuple[Any, Any]:
            return jnp.stack([c_pool[li][ix] for li in range(nl)], axis=1), jnp.stack([r_pool[li][ix] for li in range(nl)], axis=1)

        fn = jax.jit(_rfn, out_shardings=(sh_rep, sh_rep))
        _cache_put(_GDN_POOL_READ_CACHE, key, fn)
    return fn


def read_gdn_pool_slots_host(pool: SpmdGdnPool, slots: Sequence[int], mesh: Any, jax: Any, jnp: Any) -> Tuple[Any, Any]:
    nl, ns = len(pool.conv), len(slots)
    if nl <= 0 or ns <= 0:
        return None, None
    import numpy as np

    kb = _read_bucket_cap(ns)
    sh_rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
    fn = _cached_read_pool_fn(jax, jnp, nl, kb, pool.conv[0].sharding, pool.rec[0].sharding, sh_rep)
    ix_np = np.full((kb,), int(slots[0]), np.int32)
    ix_np[:ns] = [int(s) for s in slots]
    c_dev, r_dev = fn(pool.conv, pool.rec, _place_rep(jax, ix_np, sh_rep))
    c_h, r_h = jax.device_get((c_dev, r_dev))
    return c_h[:ns], r_h[:ns]


def prewarm_gdn_pool_helpers(
    pool: SpmdGdnPool, admit_buckets: Sequence[int], src_n0s: Sequence[int], cfg: Qwen35Config,
    tp: int, mesh: Any, jax: Any, jnp: Any, *, block: bool = True,
) -> SpmdGdnPool:
    nl = len(pool.conv)
    if nl <= 0:
        return pool
    import numpy as np

    sh_c, sh_r = pool.conv[0].sharding, pool.rec[0].sharding
    sh_rep, sh_cs, sh_rs = _host_admit_shardings(mesh, sh_c, sh_r)
    cdim, km1 = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    tp_ax = "tp" if (int(tp) > 1 and mesh is not None and "tp" in mesh.axis_names) else None
    pre_c_sh = rt_mesh.make_sharding(mesh, (None, tp_ax, None)) if mesh is not None else None
    pre_r_sh = rt_mesh.make_sharding(mesh, (None, tp_ax, None, None)) if mesh is not None else None
    bks = tuple(sorted({max(1, int(b)) for b in admit_buckets} | {1}))
    ready: List[Any] = []
    for kb in bks:
        fn_h = _cached_admit_host_fn(jax, jnp, nl, kb, sh_c, sh_r)
        ix_d = _place_rep(jax, np.full((kb,), -1, np.int32), sh_rep)
        cs_d = _place_rep(jax, np.zeros((kb, nl, cdim, km1), np.float32), sh_cs)
        rs_d = _place_rep(jax, np.zeros((kb, nl, nvl, dk, dv), np.float32), sh_rs)
        nc, nr = fn_h(pool.conv, pool.rec, ix_d, cs_d, rs_d)
        pool = SpmdGdnPool(nc, nr, pool.conv_hist, pool.rec_hist)
    max_r = _read_bucket_cap(bks[-1])
    read_bks = sorted({_read_bucket_cap(b) for b in bks} | {1 << k for k in range(max_r.bit_length())})
    for kb in read_bks:
        fn_r = _cached_read_pool_fn(jax, jnp, nl, kb, sh_c, sh_r, sh_rep)
        c_out, r_out = fn_r(pool.conv, pool.rec, _place_rep(jax, np.zeros((kb,), np.int32), sh_rep))
        ready.extend((c_out, r_out))
    for sn0 in sorted({max(1, int(s)) for s in src_n0s if int(s) > 0}):
        sc_tup = tuple(_cached_zero_fn(jax, jnp, (sn0, cdim, km1), jnp.float32, pre_c_sh)() for _ in range(nl))
        sr_tup = tuple(_cached_zero_fn(jax, jnp, (sn0, nvl, dk, dv), jnp.float32, pre_r_sh)() for _ in range(nl))
        for kb in (1, bks[-1]):
            fn_s = _cached_admit_stack_fn(jax, jnp, nl, sn0, kb, sh_c, sh_r, pre_c_sh, pre_r_sh)
            six_d = _place_rep(jax, np.zeros((kb,), np.int32), sh_rep)
            dix_d = _place_rep(jax, np.full((kb,), -1, np.int32), sh_rep)
            nc, nr = fn_s(pool.conv, pool.rec, sc_tup, sr_tup, six_d, dix_d)
            pool = SpmdGdnPool(nc, nr, pool.conv_hist, pool.rec_hist)
    ready.extend((pool.conv[0], pool.rec[0]))
    ready.append(_cached_row_slice_fn(jax, tuple(int(d) for d in pool.conv[0].shape), pool.conv[0].dtype, _strip_axis0_sharding(sh_c))(pool.conv[0], jnp.int32(0)))
    ready.append(_cached_row_slice_fn(jax, tuple(int(d) for d in pool.rec[0].shape), pool.rec[0].dtype, _strip_axis0_sharding(sh_r))(pool.rec[0], jnp.int32(0)))
    if block and ready:
        jax.block_until_ready(ready)
    return pool


def prewarm_gdn_state_helpers(
    n_slots: int, n_layers: int, cfg: Qwen35Config, tp: int, mesh: Any, jax: Any, jnp: Any,
    *, dp_ax: Optional[str] = None, block: bool = True,
) -> List[Any]:
    if n_slots <= 0:
        return []
    import numpy as np

    sh_rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
    if n_layers <= 0:
        out = _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)()
        if block:
            jax.block_until_ready(out)
        return [out]
    cdim, km1 = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    tp_ax = "tp" if (int(tp) > 1 and mesh is not None and "tp" in mesh.axis_names) else None
    sh_c, sh_r = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None)), rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None, None))
    out_sh_c = rt_mesh.make_sharding(mesh, (None, tp_ax, None)) if mesh is not None else None
    out_sh_r = rt_mesh.make_sharding(mesh, (None, tp_ax, None, None)) if mesh is not None else None
    c_sh, r_sh = (n_slots, cdim, km1), (n_slots, nvl, dk, dv)
    c_z, r_z = _cached_zero_fn(jax, jnp, c_sh, jnp.float32, sh_c)(), _cached_zero_fn(jax, jnp, r_sh, jnp.float32, sh_r)()
    ready: List[Any] = [c_z, r_z, _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)()]
    rep_key = _sharding_cache_key(sh_rep)
    mk_id = (id(jax), rep_key, n_slots, tuple(range(n_slots)))
    if (idx_rep := _GDN_META_CACHE[mk_id] if mk_id in _GDN_META_CACHE else None) is None:
        idx_rep = _place_rep(jax, np.arange(n_slots, dtype=np.int32), sh_rep)
        _cache_put(_GDN_META_CACHE, mk_id, idx_rep)
    hk_all = (id(jax), rep_key, tuple([True] * n_slots))
    if hk_all not in _GDN_BOOL_CACHE:
        _cache_put(_GDN_BOOL_CACHE, hk_all, _place_rep(jax, np.ones((n_slots,), np.bool_), sh_rep))
        ready.append(_GDN_BOOL_CACHE[hk_all])
    has_all = _GDN_BOOL_CACHE[hk_all]
    for sh_t, dt_sh, o_sh, z_t in ((c_sh, sh_c, out_sh_c, c_z), (r_sh, sh_r, out_sh_r, r_z)):
        o_z = _cached_zero_fn(jax, jnp, sh_t, jnp.float32, o_sh)()
        rep_z = _place_rep(jax, np.zeros(sh_t, np.float32), sh_rep)
        for src_a, src_sh in ((rep_z, sh_rep), (z_t, dt_sh), (o_z, o_sh)):
            ready.append(_cached_scatter_fn(jax, jnp, sh_t, jnp.float32, dt_sh, src_sh)(idx_rep, src_a))
        ready.append(_cached_gather_bucket_fn(jax, sh_t, jnp.float32, o_sh, ix_len=n_slots, in_sh=dt_sh)(z_t, idx_rep))
        for src_a, src_sh in ((z_t, dt_sh), (rep_z, sh_rep)):
            ready.append(_cached_gather_to_bucket_fn(jax, jnp, sh_t, sh_t, jnp.float32, dt_sh, src_sh)(src_a, idx_rep, has_all))
            ready.append(_cached_gather_merge_fn(jax, jnp, sh_t, sh_t, jnp.float32, dt_sh, src_sh)(z_t, src_a, idx_rep, has_all))
        sh1 = (1, *sh_t[1:])
        a1 = _place_rep(jax, np.zeros(sh1, np.float32), sh_rep)
        ready.append(_cached_gather_to_bucket_fn(jax, jnp, sh1, sh_t, jnp.float32, dt_sh, sh_rep)(a1, idx_rep, has_all))
        ready.append(_cached_gather_merge_fn(jax, jnp, sh1, sh_t, jnp.float32, dt_sh, sh_rep)(z_t, a1, idx_rep, has_all))
        if n_slots > 1:
            ready.append(_cached_row_slice_fn(jax, sh_t, z_t.dtype, o_sh)(z_t, jnp.int32(0)))
            if dp_ax and not tp_ax and mesh is not None:
                can_sh = rt_mesh.make_sharding(mesh, (dp_ax,))
                can_a = jax.jit(lambda x: x, out_shardings=can_sh)(z_t)
                ready.append(_cached_row_slice_fn(jax, sh_t, z_t.dtype, rt_mesh.make_sharding(mesh, ()))(can_a, jnp.int32(0)))
                ready.append(_cached_gather_to_bucket_fn(jax, jnp, sh_t, sh_t, jnp.float32, dt_sh, can_sh)(can_a, idx_rep, has_all))
                ready.append(_cached_gather_merge_fn(jax, jnp, sh_t, sh_t, jnp.float32, dt_sh, can_sh)(z_t, can_a, idx_rep, has_all))
            ready.append(_cached_pad_fn(jax, jnp, sh1, sh_t, jnp.float32, sh_rep)(a1))
            ready.append(_cached_pad_scatter_fn(jax, jnp, sh1, sh_t, jnp.float32, dt_sh, sh_rep)(idx_rep, a1))
            a1_o = jax.jit(lambda x: x, out_shardings=o_sh)(a1) if o_sh is not None else a1
            ready.append(_cached_pad_scatter_fn(jax, jnp, sh1, sh_t, jnp.float32, dt_sh, o_sh)(idx_rep, a1_o))
    if block and ready:
        jax.block_until_ready(ready)
    return ready
