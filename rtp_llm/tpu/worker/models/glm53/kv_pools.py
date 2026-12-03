# -*- coding: utf-8 -*-
"""GLM-5.3 ABI checks, DP page migration planner, DSA kernel wrappers, and KV pools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.runtime import batch_meta, kv_pools, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    ABIError,
    INDEXER_HEAD_DIM,
    OOB_PAGE,
    PAGE_SIZE,
    TAG_INDEXER_KV,
    TAG_MLA_KV,
    TAGS,
    TOPK,
    ArraySpec,
    Glm53KvPlan,
    Glm53TopkBufferPlan,
    LayerRoleError,
    indexer_record_width,
    normalize_glm53_tag,
)


def build_dp_migration_plan(
    block_tables: Sequence[Sequence[int]],
    slot_indices: Sequence[int],
    batch_bucket: int,
    dp_size: int,
    pages_per_rank: int,
    logical_to_phys: Dict[int, int],
    *,
    dp_used: Optional[Dict[int, int]] = None,
) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    staged_map = dict(logical_to_phys)
    staged_used = dict(dp_used) if dp_used is not None else {ph: lb for lb, ph in staged_map.items()}
    for lb, ph in staged_map.items():
        staged_used.setdefault(ph, lb)
    orig_map = dict(staged_map)
    orig_used = dict(staged_used)
    evict_srcs: List[Tuple[int, int]] = []
    copies: List[Tuple[int, int]] = []
    out: List[List[int]] = []
    active_phys: Set[int] = set()
    for row, slot in zip(block_tables, slot_indices):
        rank = spmd_mesh.dp_kv_rank_for_slot(slot, batch_bucket, dp_size)
        lo, hi, mapped = rank * pages_per_rank, (rank + 1) * pages_per_rank, []
        for raw_b in row:
            b = int(raw_b)
            if b == OOB_PAGE or b < 0:
                mapped.append(b)
                continue
            cur_in_map = staged_map[b] if b in staged_map else None
            if cur_in_map is not None and lo <= cur_in_map < hi and (cur_in_map not in staged_used or staged_used[cur_in_map] == b):
                staged_map[b] = cur_in_map
                staged_used[cur_in_map] = b
                active_phys.add(cur_in_map)
                mapped.append(cur_in_map)
                continue
            local_hit = next((p for p in range(lo, hi) if p in staged_used and staged_used[p] == b), None)
            if local_hit is not None:
                staged_used[local_hit] = b
                staged_map[b] = local_hit
                active_phys.add(local_hit)
                mapped.append(local_hit)
                continue
            orig_p = orig_map[b] if b in orig_map else None
            src_p: Optional[int] = None
            if orig_p is not None and (orig_p not in orig_used or orig_used[orig_p] == b):
                src_p = orig_p
            elif b in orig_used and orig_used[b] == b:
                src_p = b
            else:
                src_p = next((p for p, lb in orig_used.items() if lb == b), None)
            pref = lo + (b % pages_per_rank)
            cand = pref if pref not in staged_used else next((p for p in range(lo, hi) if p not in staged_used), None)
            if cand is None:
                raise ValueError(f"GLM-5.3 DP rank {rank} KV pool exhausted (lo={lo}, hi={hi}, block={b})")
            if src_p is not None:
                if src_p in staged_used and staged_used[src_p] == b:
                    evict_srcs.append((src_p, b))
                copies.append((src_p, cand))
            staged_used[cand] = b
            staged_map[b] = cand
            active_phys.add(cand)
            mapped.append(cand)
        out.append(mapped)
    for old_p, lb in evict_srcs:
        if old_p not in active_phys and old_p in staged_used and staged_used[old_p] == lb and staged_map[lb] != old_p:
            staged_used.pop(old_p, None)
    logical_to_phys.clear()
    logical_to_phys.update(staged_map)
    if dp_used is not None:
        dp_used.clear()
        dp_used.update(staged_used)
    return out, copies


def resolve_dp_prefill_pages(
    block_tables: Sequence[Sequence[int]],
    total_pages: int,
    logical_to_phys: Dict[int, int],
    dp_used: Dict[int, int],
) -> List[List[int]]:
    staged_map, staged_used, out = dict(logical_to_phys), dict(dp_used), []
    for lb, ph in staged_map.items():
        staged_used.setdefault(ph, lb)
    for row in block_tables:
        mapped: List[int] = []
        for raw_b in row:
            b = int(raw_b)
            if b == OOB_PAGE or b < 0:
                mapped.append(b)
                continue
            if b in staged_map:
                ph = staged_map[b]
                staged_used.setdefault(ph, b)
            elif b not in staged_used or staged_used[b] == b:
                ph = b
                staged_map[b] = ph
                staged_used[ph] = b
            else:
                cand = next((p for p in range(int(total_pages)) if p not in staged_used), None)
                if cand is None:
                    raise ValueError(f"GLM-5.3 DP KV pool exhausted during prefill (total_pages={total_pages}, block={b})")
                ph = cand
                staged_map[b] = ph
                staged_used[ph] = b
            mapped.append(ph)
        out.append(mapped)
    logical_to_phys.clear()
    logical_to_phys.update(staged_map)
    dp_used.clear()
    dp_used.update(staged_used)
    return out


def release_dp_pages(block_ids: Sequence[int], logical_to_phys: Dict[int, int], dp_used: Dict[int, int]) -> None:
    released = {int(b) for b in block_ids}
    for b in released:
        logical_to_phys.pop(b, None)
    for ph in [k for k, v in dp_used.items() if v in released]:
        dp_used.pop(ph, None)


def assert_distribution_abi(dist: Any) -> None:
    if len(dist.shape) != 1 or int(dist.shape[0]) != 3:
        raise ABIError(f"distribution shape {tuple(dist.shape)} != (3,)")


def assert_indexer_q_abi(q: Any, n_heads: int = 32, head_dim: int = INDEXER_HEAD_DIM) -> None:
    if len(q.shape) != 3 or int(q.shape[1]) != int(n_heads) or int(q.shape[2]) != int(head_dim):
        raise ABIError(f"indexer q shape {tuple(q.shape)}")


def assert_indexer_k_rows_abi(k_rows: Any, head_dim: int = INDEXER_HEAD_DIM) -> None:
    if len(k_rows.shape) != 2 or int(k_rows.shape[1]) != indexer_record_width(head_dim):
        raise ABIError(f"indexer k_rows shape {tuple(k_rows.shape)}")


def assert_folded_weights_abi(weights: Any, n_heads: int = 32) -> None:
    if len(weights.shape) != 2 or int(weights.shape[1]) != int(n_heads):
        raise ABIError(f"indexer weights shape {tuple(weights.shape)}")


def assert_mla_kv_abi(k_nope: Any, k_rope: Any, kv_lora: int = 512, rope_dim: int = 64) -> None:
    if len(k_nope.shape) != 2 or int(k_nope.shape[1]) != int(kv_lora) or len(k_rope.shape) != 2 or int(k_rope.shape[1]) != int(rope_dim):
        raise ABIError("mla kv shape mismatch")


@dataclass(frozen=True)
class DsaBlockConfig:
    split_q_enabled: bool = False
    masked_dense_enabled: bool = False
    masked_dense_limits: Tuple[int, int] = (2048, 6144)


def resolve_dsa_block_config(cfg_map: Optional[Mapping[str, Any]] = None) -> DsaBlockConfig:
    cfg = cfg_map or {}
    return DsaBlockConfig(
        batch_meta.resolve_flag(cfg, "mla_split_q", default=False).value,
        batch_meta.resolve_flag(cfg, "mla_masked_dense_prefill", default=False).value,
    )


class Glm53DsaKernels:
    def __init__(self, block_cfg: Optional[DsaBlockConfig] = None, *, topk: int = TOPK, kv_lora: int = 512, rope_dim: int = 64) -> None:
        self.block_cfg = block_cfg or DsaBlockConfig()
        self.topk, self.kv_lora, self.rope_dim = int(topk), int(kv_lora), int(rope_dim)

    def kv_append_indexer(self, cache_kv: Any, k_rows: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        del dist
        from rtp_llm.tpu.worker.kernels.glm53 import coalesced_kv_append

        return coalesced_kv_append(cache_kv, k_rows, seq_lens, page_indices, cu_q_lens, kv_layout="head_along_sublane")

    def streamindex_topk(self, q: Any, weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        from rtp_llm.tpu.worker.kernels.glm53 import streamindex_topk

        bq = min(128, max(1, int(q.shape[0])))
        return streamindex_topk(
            q,
            weights,
            cache_kv,
            seq_lens,
            page_indices,
            cu_q_lens,
            dist,
            k=self.topk,
            compression_ratio=1,
            num_kv_pages_per_block=(1, 1, 1),
            num_queries_per_block=(min(16, bq), bq, bq),
            kv_layout="head_along_sublane",
        )

    def mla_kv_update(self, k_nope: Any, k_rope: Any, cache_nope: Any, cache_rope: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Tuple[Any, Any]:
        del dist
        from rtp_llm.tpu.worker.kernels.glm53 import KVCacheLayout, KVCacheType, SparseMLAKVCacheSpec, update_sparse_mla_kv_cache

        n_pages, p_size = int(cache_nope.shape[0]), int(cache_nope.shape[1])
        ns = SparseMLAKVCacheSpec.create(KVCacheType.NOPE, KVCacheLayout.SPARSECORE, num_pages=n_pages, page_size=p_size, head_dim=self.kv_lora)
        rs = SparseMLAKVCacheSpec.create(KVCacheType.ROPE, KVCacheLayout.SPARSECORE, num_pages=n_pages, page_size=p_size, head_dim=self.rope_dim * 2)
        return update_sparse_mla_kv_cache(cache_nope, cache_rope, k_nope, k_rope, seq_lens, page_indices, cu_q_lens, nope_spec=ns, rope_spec=rs)

    def mla_attention(
        self, q_nope: Any, q_rope: Any, cache_nope: Any, cache_rope: Any, topk_indices: Any, page_indices: Any, cu_q_lens: Any, dist: Any, *, sm_scale: float, k_scale: float = 1.0, seq_lens: Any = None
    ) -> Any:
        _, _, jnp = sbind.require_worker_jax()
        sq = self.block_cfg.split_q_enabled
        out = mla_dsa.mla_split_q_dispatch(
            (q_nope if sq else jnp.concatenate([q_nope, q_rope], axis=-1)),
            cache_nope,
            cache_rope,
            topk_indices,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=sm_scale,
            k_scale=k_scale,
            q_pe=(q_rope if sq else None),
            seq_lens=seq_lens,
            split_q_enabled=sq,
            masked_dense_enabled=self.block_cfg.masked_dense_enabled,
            masked_dense_limits=self.block_cfg.masked_dense_limits,
            sparse_kwargs={"cache_layout": "sparsecore"},
        )
        return out[..., : int(q_nope.shape[-1])]


class Glm53KvPools:
    def __init__(
        self,
        kv_plan: Glm53KvPlan,
        num_blocks: Mapping[str, int],
        *,
        device: Any = None,
        layer_devices: Optional[Mapping[int, Any]] = None,
        mla_sharding: Tuple[Any, Any] = (None, None),
        indexer_sharding: Any = None,
    ) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.kv_plan = kv_plan
        self.num_blocks = {TAG_MLA_KV: int(num_blocks[TAG_MLA_KV]), TAG_INDEXER_KV: int(num_blocks[TAG_INDEXER_KV])}
        self._copy_jit_cache: Dict[Any, Any] = {}
        alloc_jits: Dict[Any, Any] = {}

        def _alloc(sp: ArraySpec, nb: int, dev: Any, sh: Any) -> Any:
            dt = jnp.uint32 if sp.dtype == "uint32" else jnp.uint8
            shp = sp.shape(nb)
            if sh is not None and spmd_mesh.is_sharding_target(sh):
                fn = alloc_jits.get((sh, shp, str(dt)))
                if fn is None:
                    fn = alloc_jits.setdefault((sh, shp, str(dt)), jax.jit(lambda _s=shp, _d=dt: jnp.zeros(_s, dtype=_d), out_shardings=sh))
                return fn()
            a = jnp.zeros(shp, dtype=dt)
            return jax.device_put(a, dev) if dev is not None else a

        dev_of = lambda l: layer_devices[l] if (layer_devices and l in layer_devices) else device
        self.mla_nope = {l: _alloc(kv_plan.mla_kv.arrays[0], self.num_blocks[TAG_MLA_KV], dev_of(l), mla_sharding[0]) for l in kv_plan.mla_kv.layer_ids}
        self.mla_rope = {l: _alloc(kv_plan.mla_kv.arrays[1], self.num_blocks[TAG_MLA_KV], dev_of(l), mla_sharding[1]) for l in kv_plan.mla_kv.layer_ids}
        self.indexer_kv = {l: _alloc(kv_plan.indexer_kv.arrays[0], self.num_blocks[TAG_INDEXER_KV], dev_of(l), indexer_sharding) for l in kv_plan.indexer_kv.layer_ids}

    def mla_pair(self, layer: int) -> Tuple[Any, Any]:
        return self.mla_nope[int(layer)], self.mla_rope[int(layer)]

    def replace_mla(self, layer: int, nope: Any, rope: Any) -> None:
        self.mla_nope[int(layer)], self.mla_rope[int(layer)] = nope, rope

    def indexer_row(self, layer: int) -> Any:
        if int(layer) not in self.indexer_kv:
            raise LayerRoleError(f"layer {layer} has no indexer_kv pool row")
        return self.indexer_kv[int(layer)]

    def replace_indexer(self, layer: int, arr: Any) -> None:
        if int(layer) not in self.indexer_kv:
            raise LayerRoleError(f"layer {layer} has no indexer_kv pool row")
        self.indexer_kv[int(layer)] = arr

    def _copy_arr(self, arr: Any, srcs: Sequence[int], dsts: Sequence[int], tok_lens: Optional[Sequence[int]], idx_cache: Dict[Any, Any]) -> Any:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        is_part = tok_lens is not None and any(int(t) < PAGE_SIZE for t in tok_lens)
        single_dev = sbind.arr_single_device(arr)
        is_sh = not (single_dev is not None and spmd_mesh.is_fully_addressable(arr))
        sh = arr.sharding if (is_sh and spmd_mesh.is_sharding_target(arr.sharding)) else None
        sh_key = ("sh", sh) if sh is not None else ("dev", spmd_mesh.ensure_local_device(jax, single_dev))
        ik = (sh_key, tuple(srcs), tuple(dsts), is_part)
        if ik not in idx_cache:
            s_np, d_np = np.asarray(srcs, np.int32), np.asarray(dsts, np.int32)
            t_np = np.asarray(tok_lens, np.int32) if is_part else None
            if sh is not None:
                put = lambda v: spmd_mesh.put_replicated_for_array(jax, arr, v)
            else:
                dv = sh_key[1]
                put = (lambda v, _d=dv: jax.device_put(v, _d)) if dv is not None else (lambda v: jnp.asarray(v))
            idx_cache[ik] = (put(s_np), put(d_np), None if t_np is None else put(t_np))
        s_dev, d_dev, t_dev = idx_cache[ik]
        ck = (sh_key[0], sh if sh is not None else sh_key[1], tuple(arr.shape), str(arr.dtype), is_part)
        if (fn := self._copy_jit_cache.get(ck)) is None:
            jkw: Dict[str, Any] = {"donate_argnums": (0,), **({"out_shardings": sh} if sh is not None else {})}
            if is_part:
                def _cp_part(a: Any, s: Any, d: Any, t: Any) -> Any:
                    fl = a.reshape(int(a.shape[0]), PAGE_SIZE, -1)
                    msk = (jnp.arange(PAGE_SIZE, dtype=jnp.int32)[None, :] < t[:, None])[:, :, None]
                    return fl.at[d].set(jnp.where(msk, fl[s], fl[d])).reshape(a.shape)

                fn = jax.jit(_cp_part, **jkw)
            else:
                fn = jax.jit(lambda a, s, d: a.at[d].set(a[s]), **jkw)
            self._copy_jit_cache[ck] = fn
        return fn(arr, s_dev, d_dev, t_dev) if is_part else fn(arr, s_dev, d_dev)

    def copy_blocks(
        self,
        source_blocks: Sequence[int],
        target_blocks: Sequence[int],
        *,
        mla_layers: Optional[Sequence[int]] = None,
        indexer_layers: Optional[Sequence[int]] = None,
        token_lengths: Optional[Sequence[int]] = None,
        src_phys_by_layer: Optional[Mapping[int, Sequence[int]]] = None,
    ) -> None:
        srcs, dsts = list(source_blocks), list(target_blocks)
        if token_lengths is not None:
            if len(token_lengths) != len(srcs):
                raise ValueError(f"token_lengths len {len(token_lengths)} != source_blocks len {len(srcs)}")
            if any(int(t) < 0 or int(t) > PAGE_SIZE for t in token_lengths):
                raise ValueError(f"token_lengths must be in [0, {PAGE_SIZE}], got {list(token_lengths)!r}")
        if not srcs:
            return
        idx_cache: Dict[Any, Any] = {}
        for l in (sorted(self.mla_nope) if mla_layers is None else mla_layers):
            ls = src_phys_by_layer[l] if (src_phys_by_layer is not None and l in src_phys_by_layer) else srcs
            mn, mr = self.mla_pair(l)
            self.replace_mla(l, self._copy_arr(mn, ls, dsts, token_lengths, idx_cache), self._copy_arr(mr, ls, dsts, token_lengths, idx_cache))
        for l in (sorted(self.indexer_kv) if indexer_layers is None else indexer_layers):
            ls = src_phys_by_layer[l] if (src_phys_by_layer is not None and l in src_phys_by_layer) else srcs
            self.replace_indexer(l, self._copy_arr(self.indexer_row(l), ls, dsts, token_lengths, idx_cache))

    def zero_blocks(self, block_ids: Sequence[int], tag: Optional[str] = None) -> None:
        if not (ids := kv_pools.norm_block_indices(block_ids, "block_ids")):
            return
        _, _, jnp = sbind.require_worker_jax()
        idx, tags = jnp.asarray(ids, jnp.int32), (TAGS if tag is None else (normalize_glm53_tag(tag),))
        if TAG_MLA_KV in tags:
            for l in list(self.mla_nope):
                self.mla_nope[l], self.mla_rope[l] = self.mla_nope[l].at[idx].set(0), self.mla_rope[l].at[idx].set(0)
        if TAG_INDEXER_KV in tags:
            for l in list(self.indexer_kv):
                self.indexer_kv[l] = self.indexer_kv[l].at[idx].set(0)

    def summary(self) -> Dict[str, Any]:
        return {"num_blocks": dict(self.num_blocks), "mla_layers": sorted(self.mla_nope), "indexer_layers": sorted(self.indexer_kv)}


class Glm53TopkBuffer:
    def __init__(self, plan: Glm53TopkBufferPlan, *, device: Any = None, lazy: bool = False) -> None:
        self.plan = plan
        if lazy:
            self.array: Any = None
            return
        jax, _, jnp = sbind.require_worker_jax()
        arr = jnp.full(plan.shape(), -1, jnp.int32)
        self.array = jax.device_put(arr, device) if device is not None else arr

    def replace(self, arr: Any) -> None:
        self.array = arr
