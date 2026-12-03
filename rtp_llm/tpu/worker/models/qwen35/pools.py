# -*- coding: utf-8 -*-
"""Qwen3.5 FullAttn KV pool and GDN per-layer recurrent/conv state containers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.config import Qwen35Config, rpa_kv_cache_shape
from rtp_llm.tpu.worker.models.qwen35.weights import SpmdStageWeights

class FullAttnKvCache:
    def __init__(
        self, num_blocks: int, page_tokens: int, num_kv_heads: int, head_dim: int, layer_indices: Sequence[int] = (0,)
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.page_tokens = int(page_tokens)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.layer_indices = tuple(int(l) for l in layer_indices)
        self.pages_per_rank = int(num_blocks)
        self.kv_shards = 1
        self.tp_size = 1
        self.layout = "replicated"
        self.shape = rpa_kv_cache_shape(self.num_blocks, self.page_tokens, self.num_kv_heads, self.head_dim)

    def state_summary(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "kv_bits": 16,
            "num_blocks": self.num_blocks,
            "page_tokens": self.page_tokens,
            "pages_per_rank": self.pages_per_rank,
            "kv_shards": self.kv_shards,
            "tp_size": self.tp_size,
            "layout": self.layout,
        }


class SpmdKvPool:
    def __init__(
        self,
        layers_or_stacked: Any,
        *,
        num_blocks: int,
        pages_per_rank: int,
        page_tokens: int,
        kv_shards: int,
        tp_size: int,
        layer_indices: Sequence[int],
        layout: str,
        prefill_mesh: Any,
        decode_mesh: Any,
        prefill_spec: Any,
        decode_spec: Any,
        local_shape: Tuple[int, ...],
        num_kv_heads: int = 1,
        head_dim: int = 128,
    ) -> None:
        if layers_or_stacked is None:
            self._layers: List[Any] = []
        elif type(layers_or_stacked) in (list, tuple):
            self._layers = list(layers_or_stacked)
        else:
            self._layers = [layers_or_stacked[i] for i in range(len(layer_indices))]
        self.num_blocks = int(num_blocks)
        self.pages_per_rank = int(pages_per_rank)
        self.page_tokens = int(page_tokens)
        self.kv_shards = int(kv_shards)
        self.tp_size = int(tp_size)
        self.layout = str(layout)
        self.layer_indices = tuple(int(l) for l in layer_indices)
        self.prefill_mesh = prefill_mesh
        self.decode_mesh = decode_mesh
        self.prefill_spec = prefill_spec
        self.decode_spec = decode_spec
        self.local_shape = tuple(int(d) for d in local_shape)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)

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
            "shape": list(self.local_shape),
            "kv_bits": 16,
            "num_blocks": self.num_blocks,
            "page_tokens": self.page_tokens,
            "pages_per_rank": self.pages_per_rank,
            "kv_shards": self.kv_shards,
            "tp_size": self.tp_size,
            "layout": self.layout,
        }


def build_spmd_kv_pool(
    cfg: Qwen35Config, num_blocks: int, page_tokens: int, layer_indices: Sequence[int], weights: SpmdStageWeights
) -> SpmdKvPool:
    _, _, jnp = w_sb.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    mc = weights.mode_cfg
    kv_sh = max(1, int(mc.decode_dp_size if mc.uses_dp else mc.prefill_cp_size)) if (mc.uses_dp or mc.uses_cp) else 1
    if num_blocks % kv_sh != 0:
        raise ValueError(f"KV pool num_blocks={num_blocks} % kv_shards={kv_sh} != 0")
    ppr = num_blocks // kv_sh
    tp = max(1, int(mc.prefill_tp_size), int(mc.decode_tp_size))
    nkv_loc = max(1, cfg.num_key_value_heads // tp) if cfg.num_key_value_heads >= tp else 1
    loc = rpa_kv_cache_shape(ppr, page_tokens, nkv_loc, cfg.head_dim)
    layout = "page_sharded" if kv_sh > 1 else ("head_sharded" if tp > 1 else "replicated")
    if not layer_indices:
        return SpmdKvPool(
            None,
            num_blocks=num_blocks,
            pages_per_rank=ppr,
            page_tokens=page_tokens,
            kv_shards=kv_sh,
            tp_size=tp,
            layer_indices=(),
            layout=layout,
            prefill_mesh=weights.prefill_mesh,
            decode_mesh=weights.decode_mesh,
            prefill_spec=P(),
            decode_spec=P(),
            local_shape=loc,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
        )
    tp_m = tp if tp > 1 and "tp" in weights.decode_mesh.axis_names else 1
    dp_d = "dp" if (kv_sh > 1 and "dp" in weights.decode_mesh.axis_names and int(weights.decode_mesh.shape["dp"]) == kv_sh) else None
    cp_p = (
        "cp"
        if (kv_sh > 1 and "cp" in weights.prefill_mesh.axis_names and int(weights.prefill_mesh.shape["cp"]) == kv_sh)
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
    return SpmdKvPool(
        layers,
        num_blocks=num_blocks,
        pages_per_rank=ppr,
        page_tokens=page_tokens,
        kv_shards=kv_sh,
        tp_size=tp,
        layer_indices=layer_indices,
        layout=layout,
        prefill_mesh=weights.prefill_mesh,
        decode_mesh=weights.decode_mesh,
        prefill_spec=pre_s,
        decode_spec=dec_s,
        local_shape=loc,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
    )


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


def _idx_rows(arr: Any, li: int, rows: Tuple[int, ...]) -> Any:
    if arr is None:
        return None
    import numpy as np

    if rows == tuple(range(len(rows))):
        return arr[int(li)][: len(rows)]
    return arr[int(li)][np.asarray(rows, np.int32)]


class _LazyView:
    def __init__(self, p: Any, k: str) -> None:
        self._p = p
        self._k = k

    def __len__(self) -> int:
        return self._p.num_layers

    def __getitem__(self, li: int) -> Any:
        stack = self._p.conv_stack if self._k == "c" else self._p.rec_stack
        return _idx_rows(stack, li, self._p.rows)


class StackedGdnStates:
    _is_spmd_stacked: bool = True

    def __init__(
        self,
        num_seqs: int,
        num_layers: int,
        conv_stack: Any,
        rec_stack: Any,
        n_phys: int,
        rows: Sequence[int],
        dp_size: int = 1,
    ) -> None:
        self.num_seqs = int(num_seqs)
        self.num_layers = int(num_layers)
        self.conv_stack = conv_stack
        self.rec_stack = rec_stack
        self.n_phys_layers = int(n_phys)
        self.rows = tuple(int(r) for r in rows)
        self.dp_size = int(dp_size)

    @property
    def conv(self) -> _LazyView:
        return _LazyView(self, "c")

    @property
    def recurrent(self) -> _LazyView:
        return _LazyView(self, "r")


class _RowLazyView:
    def __init__(self, parent: Any, row_idx: int, num_layers: int, k: str) -> None:
        self._p = parent
        self._row_idx = int(row_idx)
        self._nl = int(num_layers)
        self._k = k

    def __len__(self) -> int:
        return self._nl

    def __getitem__(self, li: int) -> Any:
        idx = int(li)
        if idx < 0:
            idx += self._nl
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
        self.parent = parent
        self.row_idx = int(row_idx)
        self.num_layers = int(num_layers)

    @property
    def conv(self) -> _RowLazyView:
        return _RowLazyView(self.parent, self.row_idx, self.num_layers, "c")

    @property
    def recurrent(self) -> _RowLazyView:
        return _RowLazyView(self.parent, self.row_idx, self.num_layers, "r")


class LazyGdnBatch:
    _is_spmd_stacked: bool = False

    def __init__(
        self, parent: Optional[StackedGdnStates], rows: Sequence[int], num_layers: int, raw_pair: Any = None
    ) -> None:
        self.parent = parent
        self.rows = tuple(int(r) for r in rows)
        self.num_layers = int(num_layers)
        self.raw_pair = raw_pair
        self.num_seqs = len(rows)

    @property
    def conv(self) -> List[Any]:
        if self.raw_pair is not None:
            return self.raw_pair[0]
        return [_idx_rows(self.parent.conv_stack, i, self.rows) for i in range(self.num_layers)]

    @property
    def recurrent(self) -> List[Any]:
        if self.raw_pair is not None:
            return self.raw_pair[1]
        return [_idx_rows(self.parent.rec_stack, i, self.rows) for i in range(self.num_layers)]


def assemble_from_lazy_rows(
    rows: Sequence[Optional[Any]], num_layers: int, concat: Any = None, zeros: Any = None
) -> GdnStackStates:
    import numpy as np

    _, _, jnp = w_sb.require_worker_jax()
    cat = concat or (lambda xs, axis=0: jnp.concatenate([jnp.asarray(x) for x in xs], axis=axis))
    zf = zeros or jnp.zeros
    out = GdnStackStates.fresh(len(rows), num_layers)
    for li in range(num_layers):
        for dst, items in (
            (out.conv, [None if r is None else r.conv[li] for r in rows]),
            (out.recurrent, [None if r is None else r.recurrent[li] for r in rows]),
        ):
            ref = next((x for x in items if x is not None), None)
            if ref is None:
                continue
            if len(items) == 1:
                dst[li] = ref
            elif all(x is None or rt_mesh._is_host_array(x) for x in items):
                dst[li] = np.concatenate([(np.asarray(x) if x is not None else np.zeros(ref.shape, ref.dtype)) for x in items], axis=0)
            else:
                jax_mod = w_sb.require_worker_jax()[0]
                host_items = [
                    np.asarray(rt_mesh.to_host_np(jax_mod, x)) if (x is not None and not rt_mesh._is_host_array(x)) else x
                    for x in items
                ]
                h_ref = next(x for x in host_items if x is not None)
                dst[li] = np.concatenate([(np.asarray(x) if x is not None else np.zeros(h_ref.shape, h_ref.dtype)) for x in host_items], axis=0)
    return out


_GDN_JIT_CACHE_MAX = 256
_GDN_ZERO_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_SCATTER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_PAD_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GDN_ROW_SLICE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_DECODE_GATHER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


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
    key = (id(jax), id(jnp), _sharding_cache_key(sh), shape, str(dtype))
    fn = _GDN_ZERO_JIT_CACHE[key] if key in _GDN_ZERO_JIT_CACHE else None
    if fn is None:
        fn = jax.jit(lambda s=shape, dt=dtype: jnp.zeros(s, dt), out_shardings=sh)
        _cache_put(_GDN_ZERO_JIT_CACHE, key, fn)
    return fn


def _cached_scatter_fn(jax: Any, jnp: Any, shape: Tuple[int, ...], dtype: Any, sh: Any) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(sh), shape, str(dtype))
    fn = _GDN_SCATTER_JIT_CACHE[key] if key in _GDN_SCATTER_JIT_CACHE else None
    if fn is None:
        fn = jax.jit(
            lambda idx, val, s=shape, dt=dtype: jnp.zeros(s, dt).at[idx].set(
                val if val.dtype == dt else val.astype(dt), mode="drop"
            ),
            out_shardings=sh,
        )
        _cache_put(_GDN_SCATTER_JIT_CACHE, key, fn)
    return fn


def _cached_pad_fn(
    jax: Any, jnp: Any, src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...], dtype: Any, sh: Any
) -> Any:
    key = (id(jax), id(jnp), _sharding_cache_key(sh), src_shape, dst_shape, str(dtype))
    fn = _GDN_PAD_JIT_CACHE[key] if key in _GDN_PAD_JIT_CACHE else None
    if fn is None:
        pad_w = ((0, int(dst_shape[0]) - int(src_shape[0])),) + ((0, 0),) * (len(src_shape) - 1)
        fn = jax.jit(
            lambda a, pw=pad_w, dt=dtype: jnp.pad(a if a.dtype == dt else a.astype(dt), pw),
            out_shardings=sh,
        )
        _cache_put(_GDN_PAD_JIT_CACHE, key, fn)
    return fn


def _cached_row_slice_fn(jax: Any, shape: Tuple[int, ...], dtype: Any, sh: Any) -> Any:
    _, _, jnp = w_sb.require_worker_jax()
    key = (id(jax), _sharding_cache_key(sh), shape, str(jnp.dtype(dtype)))
    fn = _GDN_ROW_SLICE_CACHE[key] if key in _GDN_ROW_SLICE_CACHE else None
    if fn is None:
        import jax.lax as lax

        fn = jax.jit(lambda a, r: lax.dynamic_slice_in_dim(a, r, 1, axis=0), out_shardings=sh)
        _cache_put(_GDN_ROW_SLICE_CACHE, key, fn)
    return fn


def _cached_gather_bucket_fn(jax: Any, shape: Tuple[int, ...], dtype: Any, sh: Any) -> Any:
    key = (id(jax), _sharding_cache_key(sh), shape, str(dtype))
    fn = _DECODE_GATHER_JIT_CACHE[key] if key in _DECODE_GATHER_JIT_CACHE else None
    if fn is None:
        fn = jax.jit(lambda a, ix: a[ix], out_shardings=sh)
        _cache_put(_DECODE_GATHER_JIT_CACHE, key, fn)
    return fn


def extract_gdn_single_row(stacked: StackedGdnStates, row_idx: int, num_layers: int) -> GdnStackStates:
    nl = int(num_layers)
    r = int(stacked.rows[int(row_idx)])
    out = GdnStackStates.fresh(1, nl)
    cs, rs = stacked.conv_stack, stacked.rec_stack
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
                out_sh = (
                    rt_mesh.make_sharding(sh.mesh, (None, *tuple(sh.spec[1:])))
                    if (sh is not None and "mesh" in dir(sh) and "spec" in dir(sh) and len(sh.spec) > 0 and sh.spec[0] is not None)
                    else sh
                )
                dst[li] = _cached_row_slice_fn(jax, tuple(int(d) for d in arr.shape), arr.dtype, out_sh)(arr, r_i32)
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
    gdn_states: Any,
    n_slots: int,
    n_layers: int,
    orig_to_slot: Sequence[int],
    cfg: Qwen35Config,
    tp: int,
    mesh: Any,
    jax: Any,
    jnp: Any,
    *,
    dp_ax: Optional[str] = None,
) -> Tuple[List[Any], List[Any], Any]:
    sh_rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
    if n_layers <= 0:
        has_fn = _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)
        return [], [], has_fn()
    cdim = cfg.gdn_conv_dim
    km1 = max(0, cfg.linear_conv_kernel_dim - 1)
    nvl = cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    tp_ax = "tp" if (int(tp) > 1 and "tp" in mesh.axis_names) else None
    sh_c = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None))
    sh_r = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None, None))
    c_sh, r_sh = (n_slots, cdim, km1), (n_slots, nvl, dk, dv)
    make_c_sh = _cached_zero_fn(jax, jnp, c_sh, jnp.float32, sh_c)
    make_r_sh = _cached_zero_fn(jax, jnp, r_sh, jnp.float32, sh_r)
    make_h = _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)
    if gdn_states is None:
        return [make_c_sh() for _ in range(n_layers)], [make_r_sh() for _ in range(n_layers)], make_h()
    import numpy as np

    has = [False] * n_slots
    slots = [int(s) for s in orig_to_slot]
    c_all: List[Any] = []
    r_all: List[Any] = []
    scat_c = _cached_scatter_fn(jax, jnp, c_sh, jnp.float32, sh_c)
    scat_r = _cached_scatter_fn(jax, jnp, r_sh, jnp.float32, sh_r)
    idx_by_key: Dict[Tuple[int, ...], Any] = {}

    def _fill(val: Any, target_sh: Tuple[int, ...], make_sh: Any, scat_fn: Any) -> Any:
        if val is None:
            return make_sh()
        m = min(len(slots), int(val.shape[0]))
        s_use = slots[:m]
        if not s_use:
            return make_sh()
        for sl in s_use:
            if 0 <= sl < n_slots:
                has[sl] = True
        ik = tuple(s_use)
        idx_rep = idx_by_key[ik] if ik in idx_by_key else None
        if idx_rep is None:
            idx_np = np.full((n_slots,), n_slots, np.int32)
            idx_np[:m] = s_use
            idx_rep = _place_rep(jax, idx_np, sh_rep)
            idx_by_key[ik] = idx_rep
        if rt_mesh._is_host_array(val):
            va_src = np.asarray(val[:m], np.float32)
            if m == n_slots:
                va_np = va_src
            else:
                va_np = np.zeros(target_sh, np.float32)
                va_np[:m] = va_src
            va = _place_rep(jax, va_np, sh_rep)
        elif int(val.shape[0]) == n_slots:
            va = _place_rep(jax, val, sh_rep, np_dtype=np.float32)
        elif int(val.shape[0]) < n_slots:
            src_sh = tuple(int(d) for d in val.shape)
            v_rep = _place_rep(jax, val, sh_rep, np_dtype=np.float32)
            va = _cached_pad_fn(jax, jnp, src_sh, target_sh, jnp.float32, sh_rep)(v_rep)
        else:
            va = _place_rep(jax, val[:n_slots], sh_rep, np_dtype=np.float32)
        return scat_fn(idx_rep, va)

    for li in range(n_layers):
        c_all.append(_fill(gdn_states.conv[li], c_sh, make_c_sh, scat_c))
        r_all.append(_fill(gdn_states.recurrent[li], r_sh, make_r_sh, scat_r))
    has_arr = _place_rep(jax, np.asarray(has, np.bool_), sh_rep) if any(has) else make_h()
    return c_all, r_all, has_arr


def prewarm_gdn_state_helpers(
    n_slots: int,
    n_layers: int,
    cfg: Qwen35Config,
    tp: int,
    mesh: Any,
    jax: Any,
    jnp: Any,
    *,
    dp_ax: Optional[str] = None,
    block: bool = True,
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
    sh_c = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None))
    sh_r = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None, None))
    out_sh_c = rt_mesh.make_sharding(mesh, (None, tp_ax, None)) if mesh is not None else None
    out_sh_r = rt_mesh.make_sharding(mesh, (None, tp_ax, None, None)) if mesh is not None else None
    c_sh, r_sh = (n_slots, cdim, km1), (n_slots, nvl, dk, dv)
    c_z = _cached_zero_fn(jax, jnp, c_sh, jnp.float32, sh_c)()
    r_z = _cached_zero_fn(jax, jnp, r_sh, jnp.float32, sh_r)()
    ready: List[Any] = [c_z, r_z, _cached_zero_fn(jax, jnp, (n_slots,), jnp.bool_, sh_rep)()]
    idx_rep = _place_rep(jax, np.full((n_slots,), n_slots, np.int32), sh_rep)
    ready.append(_cached_scatter_fn(jax, jnp, c_sh, jnp.float32, sh_c)(idx_rep, _place_rep(jax, np.zeros(c_sh, np.float32), sh_rep)))
    ready.append(_cached_scatter_fn(jax, jnp, r_sh, jnp.float32, sh_r)(idx_rep, _place_rep(jax, np.zeros(r_sh, np.float32), sh_rep)))
    if n_slots > 1:
        ready.append(_cached_row_slice_fn(jax, c_sh, c_z.dtype, out_sh_c)(c_z, jnp.int32(0)))
        ready.append(_cached_row_slice_fn(jax, r_sh, r_z.dtype, out_sh_r)(r_z, jnp.int32(0)))
        if dp_ax and not tp_ax and mesh is not None:
            can_sh = rt_mesh.make_sharding(mesh, (dp_ax,))
            c_can = jax.jit(lambda x: x, out_shardings=can_sh)(c_z)
            r_can = jax.jit(lambda x: x, out_shardings=can_sh)(r_z)
            ready.append(_cached_row_slice_fn(jax, c_sh, c_z.dtype, rt_mesh.make_sharding(mesh, ()))(c_can, jnp.int32(0)))
            ready.append(_cached_row_slice_fn(jax, r_sh, r_z.dtype, rt_mesh.make_sharding(mesh, ()))(r_can, jnp.int32(0)))
        c_1 = _place_rep(jax, np.zeros((1, cdim, km1), np.float32), sh_rep)
        r_1 = _place_rep(jax, np.zeros((1, nvl, dk, dv), np.float32), sh_rep)
        ready.append(_cached_pad_fn(jax, jnp, (1, cdim, km1), c_sh, jnp.float32, sh_rep)(c_1))
        ready.append(_cached_pad_fn(jax, jnp, (1, nvl, dk, dv), r_sh, jnp.float32, sh_rep)(r_1))
    if block and ready:
        jax.block_until_ready(ready)
    return ready
