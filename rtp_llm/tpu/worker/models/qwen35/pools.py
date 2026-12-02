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
    kw: Dict[str, Any] = dict(
        num_blocks=num_blocks,
        pages_per_rank=ppr,
        page_tokens=page_tokens,
        kv_shards=kv_sh,
        tp_size=tp,
        layout=("page_sharded" if kv_sh > 1 else ("head_sharded" if tp > 1 else "replicated")),
        prefill_mesh=weights.prefill_mesh,
        decode_mesh=weights.decode_mesh,
        local_shape=loc,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
    )
    if not layer_indices:
        return SpmdKvPool(None, layer_indices=(), prefill_spec=P(), decode_spec=P(), **kw)
    tp_m = tp if tp > 1 and "tp" in weights.decode_mesh.axis_names else 1
    dp_d = "dp" if (kv_sh > 1 and "dp" in weights.decode_mesh.axis_names) else None
    cp_p = "cp" if (kv_sh > 1 and "cp" in weights.prefill_mesh.axis_names) else dp_d
    tp_a = "tp" if tp_m > 1 else None
    dec_s, pre_s = P(dp_d, None, tp_a, None, None), P(cp_p, None, tp_a, None, None)
    layers = [
        rt_mesh.shard_array(jnp.zeros((ppr * kv_sh, loc[1], loc[2] * tp_m, loc[3], loc[4]), jnp.bfloat16), weights.decode_mesh, tuple(dec_s))
        for _ in layer_indices
    ]
    return SpmdKvPool(layers, layer_indices=layer_indices, prefill_spec=pre_s, decode_spec=dec_s, **kw)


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


class LazyGdnRow:
    _is_lazy_gdn_row: bool = True
    _is_spmd_stacked: bool = False

    def __init__(self, parent: Any, row_idx: int, num_layers: int) -> None:
        self.parent = parent
        self.row_idx = int(row_idx)
        self.num_layers = int(num_layers)

    def _sl(self, arr: Any) -> List[Any]:
        if arr is None:
            return []
        r = self.parent.rows[self.row_idx]
        return [arr[i][r : r + 1] for i in range(self.num_layers)]

    @property
    def conv(self) -> List[Any]:
        return self._sl(self.parent.conv_stack)

    @property
    def recurrent(self) -> List[Any]:
        return self._sl(self.parent.rec_stack)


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
            if ref is not None:
                dst[li] = cat([(x if x is not None else zf(ref.shape, ref.dtype)) for x in items], axis=0)
    return out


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
    if n_layers <= 0:
        return [], [], jnp.zeros((n_slots,), jnp.bool_)
    cdim = cfg.gdn_conv_dim
    km1 = max(0, cfg.linear_conv_kernel_dim - 1)
    nvl = cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    tp_ax = "tp" if (int(tp) > 1 and "tp" in mesh.axis_names) else None
    sh_c = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None))
    sh_r = rt_mesh.make_sharding(mesh, (dp_ax, tp_ax, None, None))
    if gdn_states is None:
        c_zeros = [jax.device_put(jnp.zeros((n_slots, cdim, km1), jnp.float32), sh_c) for _ in range(n_layers)]
        r_zeros = [jax.device_put(jnp.zeros((n_slots, nvl, dk, dv), jnp.float32), sh_r) for _ in range(n_layers)]
        return c_zeros, r_zeros, jnp.zeros((n_slots,), jnp.bool_)
    has = [False] * n_slots
    slots = [int(s) for s in orig_to_slot]
    c_all: List[Any] = []
    r_all: List[Any] = []
    sh_rep = rt_mesh.make_sharding(mesh, ())

    def _fill(val: Any, shape: Tuple[int, ...], sh: Any) -> Any:
        buf = jax.device_put(jnp.zeros(shape, jnp.float32), sh_rep)
        if val is None:
            return jax.device_put(buf, sh)
        va = jax.device_put(jnp.asarray(val, jnp.float32), sh_rep)
        s_use = slots[: int(va.shape[0])]
        for sl in s_use:
            has[sl] = True
        return jax.device_put(buf.at[jax.device_put(jnp.asarray(s_use, jnp.int32), sh_rep)].set(va), sh)

    for li in range(n_layers):
        c_all.append(_fill(gdn_states.conv[li], (n_slots, cdim, km1), sh_c))
        r_all.append(_fill(gdn_states.recurrent[li], (n_slots, nvl, dk, dv), sh_r))
    return c_all, r_all, jnp.asarray(has, jnp.bool_)
