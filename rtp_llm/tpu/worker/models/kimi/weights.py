# -*- coding: utf-8 -*-
"""Kimi-Linear device pools, safetensors weight patterns, and layer weight loader."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.runtime import bf16_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.kv_pools import NULL_SLOT
from rtp_llm.tpu.worker.weights import remote_cache as rcache, safetensors_io, spec_bind
from rtp_llm.tpu.worker.models.kimi.config import (
    SHARD_INDEX_NAME,
    TAG_KDA_STATE,
    TAG_MLA_KV,
    KimiConfig,
    KimiPoolBinding,
    KimiWeightDeviceError,
    KimiWeightError,
    _EXPERT_RE,
    _jax_triad,
    _sharded_update,
)

_LYR = r"^model\.layers\.(?P<L>\d+)\."
_ATTN = r"^model\.layers\.(?P<L>\d+)\.self_attn\."


class KimiLayerWeights(NamedTuple):
    norms: Tuple[Any, Any]
    attn: Tuple[Any, ...]
    ffn: Tuple[Any, ...]


class KimiPhaseWeights(NamedTuple):
    embed: Any
    norm: Any
    layers: Tuple[KimiLayerWeights, ...]


@dataclass(frozen=True)
class KimiPreparedBatch:
    routes: Tuple[Any, ...]
    mode: str
    total_tokens: int


@dataclass(frozen=True)
class KimiCpPrefillStaged:
    total_actual: int
    t_bucket: int
    tok_ids: Any
    q_pos: Any
    q_seq_id: Any
    valid: Any
    w_rows: Any
    w_valid: Any
    pref_pages: Any
    pref_lens: Any
    seq_slots: Any
    win_idx: Any
    tok_seq_idx: Any
    tok_first: Any
    tok_last: Any
    write_mask: Any
    final_idx: Any
    num_slots: int
    last_tok_idx: Any = None
    n_valid_seqs: int = 1
    mega_ok: bool = False


@dataclass(frozen=True)
class KimiDpDecodeStaged:
    b_actual: int
    b_bucket: int
    tok_ids: Any
    kv_ends: Any
    valid: Any
    slot_global: Any
    slot_local: Any
    pages_local: Any
    pages_global: Any
    w_row_local: Any
    w_row_global: Any
    seq_gather_idx: Any
    max_pages: int
    pages_per_rank: int
    slots_per_rank: int


@dataclass(frozen=True)
class KimiStepPrepared:
    phase: str
    main_b: int
    bsz_b: int
    pp_b: int
    seq_gather_idx: Any
    tok_d: Any
    kda_meta: Any
    mla_meta: Any
    actual_tokens: int
    mega_ok: bool
    last_tok_idx: Any = None
    n_valid_seqs: int = 1


@dataclass
class _PrefetchState:
    gid: Optional[int] = None
    fut: Any = None


@dataclass
class _PendingExpertBuf:
    w13: Any
    w2: Any
    seen: Set[Tuple[str, int]] = field(default_factory=set)


def _copy_state_slot_fn(arr: Any, sr: Any, ds: Any) -> Any:
    return arr.at[ds].set(arr[sr])


def _zero_state_slots_mask_fn(arr: Any, mask: Any) -> Any:
    _, jnp, _ = _jax_triad()
    m = mask.reshape((int(arr.shape[0]),) + (1,) * (arr.ndim - 1))
    return jnp.where(m, jnp.zeros((), arr.dtype), arr)


class KimiDevicePools:
    def __init__(self, binding: KimiPoolBinding, device: Any = None, layer_device: Any = None) -> None:
        jax, jnp, _ = _jax_triad()
        self.binding = binding
        self.device = device
        self.layer_device = layer_device
        dt_m = {"fp32": (jnp.float32, 4), "bf16": (jnp.bfloat16, 2)}
        self._recurrent: Dict[int, Any] = {}
        self._conv: Dict[int, Any] = {}
        self._latent: Dict[int, Any] = {}
        self._nbytes: Dict[str, int] = {TAG_KDA_STATE: 0, TAG_MLA_KV: 0}
        self._count = 0
        self._spmd_epoch = 0
        self._spmd_per_layer_state: Any = None
        self._spmd_conv_packed_tp = 1
        kda, mla = binding.kda_state, binding.mla_latent
        specs = (
            (self._recurrent, TAG_KDA_STATE, kda.layers, (int(kda.num_slots), *kda.recurrent_shape), kda.recurrent_dtype),
            (self._conv, TAG_KDA_STATE, kda.layers, (int(kda.num_slots), *kda.conv_shape), kda.conv_dtype),
            (self._latent, TAG_MLA_KV, mla.layers, (int(mla.num_blocks), int(mla.page_tokens), int(mla.latent_dim)), mla.dtype),
        )
        for tbl, tag, layers, shp, dt in specs:
            jdt, nb = dt_m[dt]
            for l in layers:
                tgt = layer_device(int(l)) if layer_device is not None else device
                arr = jnp.zeros(shp, dtype=jdt)
                tbl[int(l)] = jax.device_put(arr, tgt) if tgt is not None else arr
                self._nbytes[tag] += math.prod(shp) * nb
                self._count += 1

    def _get(self, tbl: Dict[int, Any], layer: int, what: str) -> Any:
        li = int(layer)
        if li not in tbl:
            raise ValueError(f"layer {layer} has no {what}")
        return tbl[li]

    def _set(self, tbl: Dict[int, Any], layer: int, arr: Any, what: str) -> None:
        li = int(layer)
        if li not in tbl or tuple(arr.shape) != tuple(tbl[li].shape):
            raise ValueError(f"replace {what}[{layer}] shape mismatch")
        self._spmd_epoch += 1
        tbl[li] = arr

    def recurrent(self, layer: int) -> Any:
        return self._get(self._recurrent, layer, "recurrent")

    def conv(self, layer: int) -> Any:
        return self._get(self._conv, layer, "conv")

    def latent(self, layer: int) -> Any:
        return self._get(self._latent, layer, "latent")

    def replace_recurrent(self, layer: int, arr: Any) -> None:
        self._set(self._recurrent, layer, arr, "recurrent")

    def replace_conv(self, layer: int, arr: Any) -> None:
        self._set(self._conv, layer, arr, "conv")

    def replace_latent(self, layer: int, arr: Any) -> None:
        self._set(self._latent, layer, arr, "latent")

    def _vslot(self, slot: Any, allow_null: bool) -> int:
        if type(slot) is int and 0 <= slot < int(self.binding.kda_state.num_slots) and (allow_null or slot != NULL_SLOT):
            return int(slot)
        raise ValueError(f"slot {slot!r} invalid")

    def _vpages(self, pages: Any, what: str) -> List[int]:
        if type(pages) in (list, tuple) and all(type(p) is int and 0 <= p < int(self.binding.mla_latent.num_blocks) for p in pages):
            return [int(p) for p in pages]
        raise ValueError(f"{what} invalid pages {pages!r}")

    def _upd(self, tbls: Tuple[Dict[int, Any], ...], layers: Sequence[int], fn: Callable[..., Any], *args: Any) -> None:
        for l in layers:
            for t in tbls:
                t[int(l)] = _sharded_update(t[int(l)], fn, *args)

    def copy_state_slot(self, src_s: int, tgt_s: int) -> None:
        sr, ds = self._vslot(src_s, True), self._vslot(tgt_s, False)
        _, jnp, _ = _jax_triad()
        self._upd((self._recurrent, self._conv), self.binding.kda_state.layers, _copy_state_slot_fn, jnp.int32(sr), jnp.int32(ds))

    def zero_state_slots(self, slots: Iterable[int]) -> None:
        sl = [self._vslot(s, True) for s in slots]
        if sl:
            import numpy as np

            _, jnp, _ = _jax_triad()
            mask = np.zeros((int(self.binding.kda_state.num_slots),), dtype=np.bool_)
            mask[sl] = True
            self._upd((self._recurrent, self._conv), self.binding.kda_state.layers, _zero_state_slots_mask_fn, jnp.asarray(mask, dtype=jnp.bool_))

    def reset_all(self) -> None:
        self._spmd_epoch += 1
        for tbl in (self._recurrent, self._conv, self._latent):
            for l, arr in list(tbl.items()):
                tbl[l] = spmd_mesh.zero_array_preserving_sharding(arr)

    def copy_latent_pages(self, source_pages: Any, target_pages: Any, layers: Any = None) -> Dict[str, Any]:
        srcs = self._vpages(source_pages, "source_pages")
        tgts = self._vpages(target_pages, "target_pages")
        mla = {int(l) for l in self.binding.mla_latent.layers}
        all_l = mla | {int(l) for l in self.binding.kda_state.layers}
        if len(srcs) != len(tgts) or len(set(tgts)) != len(tgts):
            raise ValueError("source_pages/unique target_pages length mismatch")
        if layers is not None and (
            type(layers) not in (list, tuple) or not layers or len(set(layers)) != len(layers) or any(type(l) is not int or l not in all_l for l in layers)
        ):
            raise ValueError(f"layers {layers!r} invalid")
        if srcs:
            _, jnp, _ = _jax_triad()
            sel = sorted(mla) if layers is None else [int(l) for l in layers if int(l) in mla]
            self._upd((self._latent,), sel, lambda a, s, t: a.at[t].set(a[s]), jnp.asarray(srcs, dtype=jnp.int32), jnp.asarray(tgts, dtype=jnp.int32))
        return {"copied_blocks": len(srcs), "completed": True}

    def free_latent_pages(self, pages: Any) -> Dict[str, Any]:
        norm = self._vpages(pages, "block_ids")
        if norm:
            _, jnp, _ = _jax_triad()
            self._upd((self._latent,), self.binding.mla_latent.layers, lambda a, i: a.at[i].set(0), jnp.asarray(norm, dtype=jnp.int32))
        return {"freed_blocks": len(norm), "completed": True}

    def summary(self) -> Dict[str, Any]:
        kda, mla = self.binding.kda_state, self.binding.mla_latent
        dev_str = str(self.device.device_kind) if self.device is not None else "None"
        return {
            "ready": True,
            "device": dev_str,
            "arrays": self._count,
            "kda_state": {
                "layers": len(kda.layers),
                "num_slots": int(kda.num_slots),
                "recurrent_shape": list(kda.recurrent_shape),
                "conv_shape": list(kda.conv_shape),
                "bytes": self._nbytes[TAG_KDA_STATE],
            },
            "mla_kv": {
                "layers": len(mla.layers),
                "num_blocks": int(mla.num_blocks),
                "page_tokens": int(mla.page_tokens),
                "latent_dim": int(mla.latent_dim),
                "bytes": self._nbytes[TAG_MLA_KV],
            },
        }


def _layers_sel(sel: str, cfg: KimiConfig) -> Tuple[int, ...]:
    return {
        "kda": cfg.kda_layers,
        "mla": cfg.full_attn_layers,
        "all": tuple(range(cfg.num_hidden_layers)),
        "moe": cfg.moe_layers,
        "dense": cfg.dense_layers,
    }[sel]


WEIGHT_PATTERNS: Tuple[spec_bind.WeightPattern, ...] = tuple(
    spec_bind.WeightPattern(*r)
    for r in (
        *(
            (rf"^{rx}\.weight$", "root", k, "root", "BF16", sh)
            for rx, k, sh in (
                (r"model\.embed_tokens", "model.embed_tokens", lambda c: (c.vocab_size, c.hidden_size)),
                (r"lm_head", "lm_head", lambda c: (c.vocab_size, c.hidden_size)),
                (r"model\.norm", "model.norm", lambda c: (c.hidden_size,)),
            )
        ),
        *(
            (_LYR + rf"{s}_layernorm\.weight$", "norm", f"layers.{{L}}.ln_{k}", "all", "BF16", lambda c: (c.hidden_size,))
            for s, k in (("input", "input"), ("post_attention", "post"))
        ),
        *(
            (_ATTN + rf"{p}_proj\.weight$", "kda", f"layers.{{L}}.kda.{p}_proj", "kda", "BF16", lambda c: (c.kda_proj_size, c.hidden_size))
            for p in ("q", "k", "v")
        ),
        *(
            (_ATTN + rf"{p}_conv1d\.weight$", "kda", f"layers.{{L}}.kda.{p}_conv1d", "kda", "BF16", lambda c: (c.kda_proj_size, 1, c.conv_kernel))
            for p in ("q", "k", "v")
        ),
        *(
            (
                _ATTN + rf"{p}_{ab}_proj\.weight$",
                "kda",
                f"layers.{{L}}.kda.{p}_{ab}_proj",
                "kda",
                "BF16",
                (lambda c: (c.kda_head_dim, c.hidden_size)) if ab == "a" else (lambda c: (c.kda_proj_size, c.kda_head_dim)),
            )
            for p in ("f", "g")
            for ab in ("a", "b")
        ),
        *(
            (_ATTN + rx, "kda", f"layers.{{L}}.kda.{k}", "kda", dt, sh)
            for rx, k, sh, dt in (
                (r"b_proj\.weight$", "b_proj", lambda c: (c.kda_num_heads, c.hidden_size), "BF16"),
                (r"A_log$", "A_log", lambda c: (1, 1, c.kda_num_heads, 1), "F32"),
                (r"dt_bias$", "dt_bias", lambda c: (c.kda_proj_size,), "F32"),
                (r"o_norm\.weight$", "o_norm", lambda c: (c.kda_head_dim,), "BF16"),
                (r"o_proj\.weight$", "o_proj", lambda c: (c.hidden_size, c.kda_proj_size), "BF16"),
            )
        ),
        *(
            (_ATTN + rf"{k}\.weight$", "mla", f"layers.{{L}}.mla.{k}", "mla", "BF16", sh)
            for k, sh in (
                ("q_proj", lambda c: (c.mla_q_proj_size, c.hidden_size)),
                ("kv_a_proj_with_mqa", lambda c: (c.mla_kv_a_size, c.hidden_size)),
                ("kv_b_proj", lambda c: (c.mla_kv_b_size, c.kv_lora_rank)),
                ("kv_a_layernorm", lambda c: (c.kv_lora_rank,)),
                ("o_proj", lambda c: (c.hidden_size, c.num_attention_heads * c.v_head_dim)),
            )
        ),
        *(
            (_LYR + rf"block_sparse_moe\.{rx}$", "moe", f"layers.{{L}}.moe.{k}", "moe", "BF16", sh)
            for rx, k, sh in (
                (r"gate\.weight", "gate", lambda c: (c.num_experts, c.hidden_size)),
                (r"gate\.e_score_correction_bias", "e_score_correction_bias", lambda c: (c.num_experts,)),
                (r"shared_experts\.gate_proj\.weight", "shared.gate_proj", lambda c: (c.moe_intermediate_size * c.num_shared_experts, c.hidden_size)),
                (r"shared_experts\.up_proj\.weight", "shared.up_proj", lambda c: (c.moe_intermediate_size * c.num_shared_experts, c.hidden_size)),
                (r"shared_experts\.down_proj\.weight", "shared.down_proj", lambda c: (c.hidden_size, c.moe_intermediate_size * c.num_shared_experts)),
            )
        ),
        *(
            (
                _LYR + rf"block_sparse_moe\.experts\.(?P<E>\d+)\.{p}\.weight$",
                "moe",
                f"layers.{{L}}.moe.experts.{{E}}.{p}",
                "moe",
                "BF16",
                (lambda c: (c.hidden_size, c.moe_intermediate_size)) if p == "w2" else (lambda c: (c.moe_intermediate_size, c.hidden_size)),
                True,
            )
            for p in ("w1", "w3", "w2")
        ),
        *(
            (
                _LYR + rf"mlp\.{p}_proj\.weight$",
                "dense",
                f"layers.{{L}}.dense.{p}_proj",
                "dense",
                "BF16",
                (lambda c: (c.hidden_size, c.intermediate_size)) if p == "down" else (lambda c: (c.intermediate_size, c.hidden_size)),
            )
            for p in ("gate", "up", "down")
        ),
    )
)


def map_weight_name(name: str, cfg: KimiConfig) -> Any:
    return spec_bind.map_weight_name(
        name,
        WEIGHT_PATTERNS,
        lambda c: (c.pattern.layers == "root" or c.layer in _layers_sel(c.pattern.layers, cfg))
        and (not c.pattern.per_expert or 0 <= int(c.expert) < cfg.num_experts),
        error=KimiWeightError,
    )


@dataclass(frozen=True)
class LayerSlicePlan:
    layers: Tuple[int, ...]
    names: Tuple[str, ...]
    fp32_exceptions: Tuple[str, ...] = ()


def load_shard_refs(d: str) -> Dict[str, Any]:
    return spec_bind.load_shard_refs(d, indexed=True, error=KimiWeightError)


def has_shard_index(d: Any) -> bool:
    return os.path.isfile(os.path.join(str(d), SHARD_INDEX_NAME))


def normalized_shape(n: str, sh: Sequence[int]) -> Tuple[int, ...]:
    d = tuple(int(x) for x in sh)
    if n.endswith("A_log") and len(d) == 4 and d[0] == d[1] == d[3] == 1:
        return (d[2],)
    return d


def layer_slice_plan(refs: Dict[str, Any], cfg: KimiConfig, layers: Optional[Sequence[int]] = None) -> LayerSlicePlan:
    sel = tuple(range(cfg.num_hidden_layers)) if layers is None else tuple(int(l) for l in layers)
    if not sel or any(not 0 <= l < cfg.num_hidden_layers for l in sel):
        raise ValueError(f"invalid layers slice {sel!r}")
    names = [n for n in sorted(refs) if (m := map_weight_name(n, cfg)).layer is None or m.layer in sel]
    return LayerSlicePlan(sel, tuple(names), tuple(n for n in names if n.endswith(("A_log", "dt_bias"))))


def _natural_layer_key(n: str) -> Tuple[int, str]:
    m = re.match(r"^layers\.(\d+)\.", n)
    return (int(m.group(1)), n) if m is not None else (-1, n)


def _leaf_dtype(k: str) -> str:
    return "fp32" if k.endswith((".A_log", ".dt_bias")) else "bf16"


class KimiDeviceWeights:
    def __init__(self, leaves: Mapping[str, Any], source: str) -> None:
        self._leaves = dict(leaves)
        self.source = str(source)

    def __getitem__(self, k: str) -> Any:
        if k not in self._leaves:
            raise KimiWeightDeviceError(f"device leaf {k!r} missing")
        return self._leaves[k]

    def __contains__(self, k: str) -> bool:
        return k in self._leaves

    def weight_keys(self) -> Tuple[str, ...]:
        return tuple(sorted(self._leaves))

    def summary(self) -> Dict[str, Any]:
        f = sum(1 for k in self._leaves if _leaf_dtype(k) == "fp32")
        return {
            "source": self.source,
            "device_leaves": len(self._leaves),
            "fp32_leaves": f,
            "bf16_leaves": len(self._leaves) - f,
        }


def load_device_layers(
    model_dir: str,
    cfg: KimiConfig,
    plan: LayerSlicePlan,
    device: Any = None,
    device_of: Optional[Callable[[str], Any]] = None,
    quant_moe_fn: Optional[Callable[[Any], Tuple[Any, Any]]] = None,
) -> KimiDeviceWeights:
    import numpy as np

    jax, jnp, lax = _jax_triad()
    refs = load_shard_refs(model_dir)
    use_rem = bool(rcache.find_manifest_source(model_dir))
    by_k = {m.runner_key: n for n in plan.names if (m := map_weight_name(n, cfg)).runner_key != "lm_head"}
    spec: Dict[str, Tuple[Tuple[int, ...], str]] = {}
    exps: Dict[int, Dict[str, Dict[int, Tuple[int, ...]]]] = {}
    want = set(range(cfg.num_experts))
    groups: Dict[int, List[str]] = {}
    for k, n in sorted(by_k.items()):
        groups.setdefault(_natural_layer_key(k)[0], []).append(k)
        shp = normalized_shape(n, refs[n].shape)
        m = _EXPERT_RE.match(k)
        if m is not None:
            exps.setdefault(int(m.group(1)), {}).setdefault(m.group(3), {})[int(m.group(2))] = shp
        else:
            spec[k] = (shp, _leaf_dtype(k))
    for lyr, mats in sorted(exps.items()):
        if any(set(mats[mt] if mt in mats else {}) != want for mt in ("w1", "w3", "w2")):
            raise KimiWeightDeviceError(f"layer {lyr} expert coverage incomplete")
        inter, hidden = int(mats["w1"][0][0]), int(mats["w1"][0][1])
        spec[f"layers.{lyr}.moe.w13"] = ((cfg.num_experts, hidden, 2 * inter), "bf16")
        spec[f"layers.{lyr}.moe.w2"] = ((cfg.num_experts, inter, hidden), "bf16")
    order = sorted(groups)
    nxt_g = {g: order[i + 1] for i, g in enumerate(order[:-1])}
    cache: Dict[str, Any] = {}
    st = _PrefetchState()
    leaves: Dict[str, Any] = {}
    pending: Dict[int, _PendingExpertBuf] = {}

    def _put(a: Any, k: str) -> Any:
        tgt = device_of(k) if device_of is not None else device
        return jax.device_put(a, tgt) if tgt is not None else a

    def _fetch(gid: int) -> Dict[str, Any]:
        return safetensors_io.read_tensors_batch(
            model_dir, [refs[by_k[k]] for k in (groups[gid] if gid in groups else ())], bf16_as_u16=True, allow_lru=False, error=KimiWeightError
        )

    def _obtain(k: str, pool: ThreadPoolExecutor) -> Any:
        n, ref = by_k[k], refs[by_k[k]]
        shp = normalized_shape(n, ref.shape)
        if not use_rem:
            return safetensors_io.read_tensor(model_dir, ref, bf16_as_u16=(_leaf_dtype(k) == "bf16"), error=KimiWeightError).reshape(shp)
        if n not in cache:
            gid = _natural_layer_key(k)[0]
            cache.clear()
            fut = st.fut
            st.fut = None
            if fut is not None and st.gid == gid:
                cache.update(fut.result())
            else:
                if fut is not None:
                    fut.result()
                cache.update(_fetch(gid))
            ng = nxt_g[gid] if gid in nxt_g else None
            if ng is not None:
                st.gid = ng
                st.fut = pool.submit(_fetch, ng)
        arr = cache.pop(n)
        if ref.dtype == "BF16" and _leaf_dtype(k) != "bf16":
            arr = bf16_wire.bf16_u16_to_f32(arr)
        return arr.reshape(shp)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for k in sorted(by_k, key=_natural_layer_key):
                m = _EXPERT_RE.match(k)
                if m is not None:
                    lyr, exp, mat = int(m.group(1)), int(m.group(2)), m.group(3)
                    w13_sp, w2_sp = spec[f"layers.{lyr}.moe.w13"][0], spec[f"layers.{lyr}.moe.w2"][0]
                    inter = int(w2_sp[1])
                    buf = pending[lyr] if lyr in pending else None
                    if buf is None:
                        buf = pending[lyr] = _PendingExpertBuf(
                            w13=np.empty(w13_sp, np.uint16), w2=np.empty(w2_sp, np.uint16)
                        )
                    u16_t = bf16_wire.as_bf16_u16(_obtain(k, pool), preserve_special=True).T
                    if mat == "w2":
                        buf.w2[exp] = u16_t
                    else:
                        sl = slice(0, inter) if mat == "w1" else slice(inter, None)
                        buf.w13[exp, :, sl] = u16_t
                    buf.seen.add((mat, exp))
                    if len(buf.seen) == 3 * cfg.num_experts:
                        for mk, ba in ((f"layers.{lyr}.moe.w13", buf.w13), (f"layers.{lyr}.moe.w2", buf.w2)):
                            am = lax.bitcast_convert_type(_put(ba, mk), jnp.bfloat16)
                            if quant_moe_fn is None:
                                leaves[mk] = am
                            else:
                                q, sc = quant_moe_fn(am)
                                leaves[mk] = q
                                leaves[mk + "_scale"] = sc
                        del pending[lyr]
                else:
                    arr = _obtain(k, pool)
                    u = bf16_wire.as_bf16_u16(arr, preserve_special=True) if spec[k][1] != "fp32" else None
                    if u is None:
                        leaves[k] = _put(np.asarray(arr, dtype=np.float32), k)
                    else:
                        u_w = u if u.flags.writeable else np.array(u, np.uint16, copy=True)
                        leaves[k] = lax.bitcast_convert_type(_put(u_w, k), jnp.bfloat16)
        finally:
            cache.clear()
            if st.fut is not None:
                st.fut.cancel()
    if pending or {k for k in leaves if not k.endswith("_scale")} != set(spec):
        raise KimiWeightDeviceError("materialized leaves mismatch device spec")
    return KimiDeviceWeights(leaves, "self_load")
