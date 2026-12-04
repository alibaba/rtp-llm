# -*- coding: utf-8 -*-
"""Reusable SPMD TPU runner base, step executor, shared BF16 SPMD KV pool, and linear/opaque wire helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_MODE,
    INPUT_POSITIONS, INPUT_Q_LENS, INPUT_SEQ_LENS, MODE_DECODE, MODE_PREFILL, MTP_INPUT_REQUEST_SLOTS,
)

from . import aot_compile, batch_meta, compile_cache, pd_wire, spmd_mesh
from .async_spec_pipeline import PreEnqueueError
from .runner_base import TpuModelRunnerBase, require_worker_jax, resolve_runner_input_ids

__all__ = [
    "SpmdKvPool", "SpmdPlanSpec", "SpmdStepExecutor", "TpuSpmdRunner",
    "prewarm_sampling_and_future_map", "resolve_future_map_buckets", "resolve_spmd_plan", "update_future_map_greedy",
]

_DEF_PREFILL_BUCKETS = (64, 128, 256, 512, 1024, 2048)
_DEF_DECODE_BUCKETS = (1, 2, 4, 8, 16, 32)
_PAD_1D_JIT_CACHE: Dict[Any, Any] = {}
_PAD_2D_JIT_CACHE: Dict[Any, Any] = {}
_BCAST_ROWS_JIT_CACHE: Dict[Any, Any] = {}
_SINGLE_DEV_SHARDING_CACHE: Dict[int, Any] = {}


@dataclass(frozen=True)
class SpmdPlanSpec:
    mode: spmd_mesh.ParallelModeConfig
    layer_range: Optional[Tuple[int, int]]
    is_first_stage: bool
    is_last_stage: bool
    prefill_token_buckets: Tuple[int, ...]
    decode_buckets: Tuple[int, ...]
    cp_attn_mode: str = "ring"
    enable_cuda_graph: bool = True
    uses_spmd_unified: bool = True

    def stage_devices(self, devices: Optional[Sequence[Any]] = None) -> List[Any]:
        devs = list(devices) if devices is not None else list(require_worker_jax("spmd_runner", "stage_devices").devices())
        sl = spmd_mesh.slice_stage_devices(devs, pp_size=self.mode.pp_size, pp_rank=self.mode.pp_rank)
        n = max(1, self.mode.stage_devices_count)
        return sl[:n] if len(sl) >= n else sl

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            **self.mode.summary(),
            "uses_spmd_unified": self.uses_spmd_unified,
            "is_first_stage": self.is_first_stage,
            "is_last_stage": self.is_last_stage,
            "cp_attn_mode": self.cp_attn_mode,
            "enable_cuda_graph": self.enable_cuda_graph,
            "prefill_token_buckets": list(self.prefill_token_buckets),
            "decode_buckets": list(self.decode_buckets),
        }
        if self.layer_range is not None:
            return {**out, "layer_range": [int(self.layer_range[0]), int(self.layer_range[1])]}
        return out


def resolve_spmd_plan(
    cfg_map: Optional[Mapping[str, Any]], *, is_moe: bool = True, supports_pp: bool = True, num_layers: int = 0,
    visible_devices: Optional[int] = None, default_prefill_buckets: Tuple[int, ...] = _DEF_PREFILL_BUCKETS,
    default_decode_buckets: Tuple[int, ...] = _DEF_DECODE_BUCKETS, require_cp_eq_dp: bool = False,
) -> SpmdPlanSpec:
    cfg = dict(cfg_map or {})
    mode = spmd_mesh.resolve_parallel_mode(cfg, is_moe=is_moe, supports_pp=supports_pp, visible_devices=visible_devices)
    if (require_cp_eq_dp and mode.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED
            and mode.uses_cp and mode.uses_dp and mode.prefill_cp_size != mode.decode_dp_size):
        raise spmd_mesh.ParallelConfigError(
            f"page_sharded requires cp==dp (cp={mode.prefill_cp_size}, dp={mode.decode_dp_size})"
        )
    raw_lr = cfg["layer_range"] if "layer_range" in cfg else None
    lr: Optional[Tuple[int, int]] = None
    if raw_lr is not None:
        if (
            len(raw_lr) != 2
            or int(raw_lr[0]) < 0
            or int(raw_lr[1]) < int(raw_lr[0])
            or (num_layers > 0 and int(raw_lr[1]) > int(num_layers))
        ):
            raise ValueError(f"Invalid layer_range={raw_lr!r} for num_layers={num_layers}")
        lr = (int(raw_lr[0]), int(raw_lr[1]))
    elif mode.pp_size > 1 and num_layers > 0:
        per = max(1, int(num_layers) // mode.pp_size)
        end = int(num_layers) if mode.pp_rank == mode.pp_size - 1 else min(int(num_layers), (mode.pp_rank + 1) * per)
        lr = (mode.pp_rank * per, end)
    pb = batch_meta.positive_buckets(
        cfg["prefill_token_buckets"] if "prefill_token_buckets" in cfg else None, "prefill_token_buckets"
    ) or tuple(default_prefill_buckets)
    max_bs = max(
        int((cfg["max_generate_batch_size"] if "max_generate_batch_size" in cfg else 0) or 0),
        int((cfg["concurrency_limit"] if "concurrency_limit" in cfg else 0) or 0),
    )
    if "decode_buckets" in cfg and cfg["decode_buckets"]:
        db = batch_meta.positive_buckets(cfg["decode_buckets"], "decode_buckets")
        if max_bs > 0 and max(db) < max_bs:
            raise ValueError(f"decode_buckets max={max(db)} < batch limit {max_bs}")
    else:
        dp_extra = {16, 32, 64} if mode.decode_dp_size > 1 else set()
        bs_extra = ({1 << k for k in range(max_bs.bit_length())} | {max_bs}) if max_bs > 0 else set()
        db = tuple(sorted(set(default_decode_buckets) | dp_extra | bs_extra))
    cp_attn = str((cfg["cp_attn_mode"] if "cp_attn_mode" in cfg else None) or "ring").strip().lower()
    if cp_attn not in ("ring", "allgather"):
        raise ValueError(f"cp_attn_mode must be 'ring' or 'allgather', got {cp_attn!r}")
    dg = cfg["decode_jit"] if "decode_jit" in cfg else True
    return SpmdPlanSpec(
        mode,
        lr,
        bool(cfg["is_first_stage"] if "is_first_stage" in cfg else (mode.pp_rank == 0)),
        bool(cfg["is_last_stage"] if "is_last_stage" in cfg else (mode.pp_rank == max(0, mode.pp_size - 1))),
        pb,
        db,
        cp_attn,
        bool(cfg["enable_cuda_graph"] if "enable_cuda_graph" in cfg else dg),
    )


class SpmdKvPool:
    """Page-sharded / head-sharded BF16 SPMD KV pool compatible with pd_wire & kv_pools."""

    kv_bits: int = 16
    scale_layers: Optional[List[Any]] = None

    def __init__(
        self, num_layers: int, num_ranks: int, pages_per_rank: int, page_size: int, num_kv_heads: int,
        head_dim: int, mesh: Any, *, outer_axis: Optional[str] = "dp", tp_axis: Optional[str] = None,
        tp_size: int = 1, num_pages: Optional[int] = None,
    ) -> None:
        from jax.sharding import PartitionSpec as P

        self.num_layers = int(num_layers)
        self.num_ranks = max(1, int(num_ranks))
        self.pages_per_rank = max(1, int(pages_per_rank))
        self.page_size = int(page_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.tp_size = max(1, int(tp_size))
        self.physical_ranks = self.num_ranks if (outer_axis is not None or self.num_ranks == 1) else 1
        phys_cap = self.num_ranks * self.pages_per_rank
        if num_pages is not None and int(num_pages) > phys_cap:
            raise ValueError(f"SpmdKvPool num_pages={int(num_pages)} exceeds capacity {phys_cap}")
        self.num_pages = int(num_pages) if num_pages is not None else phys_cap
        self.mesh = mesh
        self.outer_axis = outer_axis if self.physical_ranks > 1 else None
        self.tp_axis = tp_axis if self.tp_size > 1 else None
        self.pspec = P(self.outer_axis, None, None, self.tp_axis, None)
        self.sharding = spmd_mesh.make_sharding(mesh, tuple(self.pspec))
        self._mover_cache: Tuple[Any, Any] = (None, None)
        self.layers: List[Any] = []
        self.reset_layers()

    def block_shape(self) -> Tuple[int, int, int, int]:
        return (self.page_size, (2 * self.num_kv_heads + 1) // 2, 2, ((self.head_dim + 127) // 128) * 128)

    def block_nbytes(self) -> int:
        return math.prod(self.block_shape()) * 2

    def physical_loc(self, rank: int, local_page: int) -> Tuple[int, int]:
        if self.physical_ranks == 1 and self.num_ranks > 1:
            return (0, int(rank) * self.pages_per_rank + int(local_page))
        return (int(rank), int(local_page))

    def replace_layer(self, layer: int, arr: Any) -> None:
        self.layers[int(layer)] = arr

    def replace_all(self, arrs: Sequence[Any]) -> None:
        self.layers = list(arrs)

    def _alloc_local(self, r: int, bid: int) -> int:
        if (r, bid) in self._rank_block_map:
            return self._rank_block_map[(r, bid)]
        used = self._rank_used_pages[r]
        ppr = self.pages_per_rank
        start = self._rank_next_page[r] % ppr
        cand = next(((start + off) % ppr for off in range(ppr) if (start + off) % ppr not in used), None)
        if cand is None:
            raise PreEnqueueError(f"SpmdKvPool rank {r} exhausted (pages_per_rank={ppr}, bid={bid})")
        used.add(cand)
        self._rank_block_map[(r, bid)] = cand
        self._rank_next_page[r] = (cand + 1) % ppr
        return cand

    def block_loc(self, block_id: int, *, allocate: bool = False) -> Tuple[int, int]:
        bid = int(block_id)
        if bid in self._block_loc_map:
            return self.physical_loc(*self._block_loc_map[bid])
        if self.num_ranks <= 1 and not 0 <= bid < self.pages_per_rank:
            raise ValueError(f"SpmdKvPool block_id={bid} out of range [0, {self.pages_per_rank})")
        r = 0 if self.num_ranks <= 1 else (bid // self.pages_per_rank) % self.num_ranks
        lp = bid if self.num_ranks <= 1 else (self._alloc_local(r, bid) if allocate else (bid % self.pages_per_rank))
        if allocate:
            self._block_loc_map[bid] = (r, lp)
        return self.physical_loc(r, lp)

    def _plan_seq_pages(
        self,
        block_tables: Sequence[Sequence[int]],
        slot_indices: Optional[Sequence[int]] = None,
        batch_bucket: Optional[int] = None,
    ) -> List[int]:
        if not block_tables:
            return []
        if self.num_ranks == 1:
            seen = set(self._block_loc_map)
            for row in block_tables:
                for b in row:
                    bi = int(b)
                    if not 0 <= bi < self.pages_per_rank:
                        raise PreEnqueueError(f"SpmdKvPool block_id={bi} out of range [0, {self.pages_per_rank})")
                    seen.add(bi)
            if len(seen) > self.num_pages:
                raise PreEnqueueError(f"SpmdKvPool exhausted (num_pages={self.num_pages})")
            return [0] * len(block_tables)
        n = len(block_tables)
        raw_eff = max(n, self.num_ranks) if batch_bucket is None else max(int(batch_bucket), self.num_ranks)
        eff = ((raw_eff + self.num_ranks - 1) // self.num_ranks) * self.num_ranks
        sim_bids: List[set] = [set() for _ in range(self.num_ranks)]
        for rk, bi in self._rank_block_map:
            sim_bids[rk].add(bi)
        sim_loc: Dict[int, int] = {bi: loc[0] for bi, loc in self._block_loc_map.items()}
        total_used, sim_seq_rank, batch_bid_rank = len(sim_loc), {}, {}
        batch_rank_counts, ranks = [0] * self.num_ranks, [-1] * n

        def _slot_rank(i: int, fallback: int) -> int:
            if slot_indices is not None and i < len(slot_indices) and slot_indices[i] is not None:
                sv = int(slot_indices[i])
                if sv >= 0:
                    return spmd_mesh.dp_kv_rank_for_slot(sv % eff, eff, self.num_ranks)
            return fallback

        def _apply_row(r: int, row: Sequence[int]) -> None:
            nonlocal total_used
            for b in row:
                bi = int(b)
                if bi < 0:
                    raise PreEnqueueError(f"SpmdKvPool invalid negative block_id={bi}")
                if bi in batch_bid_rank and batch_bid_rank[bi] != r:
                    raise PreEnqueueError(
                        f"SpmdKvPool block_id={bi} shared across different ranks in batch ({batch_bid_rank[bi]} vs {r})"
                    )
                batch_bid_rank[bi] = r
                if bi not in sim_bids[r]:
                    if len(sim_bids[r]) >= self.pages_per_rank:
                        raise PreEnqueueError(
                            f"SpmdKvPool rank {r} exhausted (pages_per_rank={self.pages_per_rank}, bid={bi})"
                        )
                    if bi not in sim_loc:
                        if total_used >= self.num_pages:
                            raise PreEnqueueError(f"SpmdKvPool exhausted (num_pages={self.num_pages}, bid={bi})")
                        total_used += 1
                    elif sim_loc[bi] != r:
                        sim_bids[sim_loc[bi]].discard(bi)
                    sim_bids[r].add(bi)
                    sim_loc[bi] = r

        for i, row in enumerate(block_tables):
            if row and (root := int(row[0])) in self._seq_rank_by_root:
                r = self._seq_rank_by_root[root]
                ranks[i] = r
                batch_rank_counts[r] += 1
                _apply_row(r, row)
        for i, row in enumerate(block_tables):
            if ranks[i] != -1:
                continue
            if not row:
                base_r = _slot_rank(i, i % self.num_ranks)
                r = min(
                    range(self.num_ranks),
                    key=lambda rk: (batch_rank_counts[rk], len(sim_bids[rk]), (rk - base_r) % self.num_ranks),
                )
            else:
                root = int(row[0])
                if root in sim_seq_rank:
                    r = sim_seq_rank[root]
                else:
                    base_r, uniq_bids = _slot_rank(i, root % self.num_ranks), {int(b) for b in row}
                    r = min(
                        range(self.num_ranks),
                        key=lambda rk: (
                            0 if len(sim_bids[rk]) + len(uniq_bids - sim_bids[rk]) <= self.pages_per_rank else 1,
                            batch_rank_counts[rk],
                            len(sim_bids[rk]),
                            (rk - base_r) % self.num_ranks,
                        ),
                    )
                    sim_seq_rank[root] = r
                _apply_row(r, row)
            batch_rank_counts[r] += 1
            ranks[i] = r
        return ranks

    def check_capacity_for_batch(
        self, block_tables: Sequence[Sequence[int]], slot_indices: Optional[Sequence[int]] = None,
        batch_bucket: Optional[int] = None,
    ) -> List[int]:
        return self._plan_seq_pages(block_tables, slot_indices=slot_indices, batch_bucket=batch_bucket)

    def assign_seq_pages(
        self, block_tables: Sequence[Sequence[int]], slot_indices: Optional[Sequence[int]] = None,
        batch_bucket: Optional[int] = None,
    ) -> Tuple[List[int], List[List[int]]]:
        n = len(block_tables)
        if not n:
            return [], []
        ranks = self.check_capacity_for_batch(block_tables, slot_indices, batch_bucket)
        if self.num_ranks == 1:
            for bid in (int(b) for row in block_tables for b in row):
                if bid not in self._block_loc_map:
                    self._block_loc_map[bid] = (0, bid)
            return ranks, [[int(b) for b in row] for row in block_tables]
        import jax

        local_tables: List[List[int]] = []
        for r, row in zip(ranks, block_tables):
            if row:
                root = int(row[0])
                if root not in self._seq_rank_by_root:
                    self._seq_rank_by_root[root] = r
            loc_row: List[int] = []
            for bid in row:
                bi = int(bid)
                lp = self._alloc_local(r, bi)
                prev = self._block_loc_map[bi] if bi in self._block_loc_map else None
                if prev is not None and prev != (r, lp):
                    pr, pl = self.physical_loc(*prev)
                    dr, dl = self.physical_loc(r, lp)
                    if self._mover_cache[0] != self.sharding:
                        mv_fn = jax.jit(
                            lambda a, sr, sp, tr, tp_: a.at[tr, tp_].set(a[sr, sp]),
                            donate_argnums=(0,),
                            out_shardings=self.sharding,
                        )
                        self._mover_cache = (self.sharding, mv_fn)
                    self.layers = [self._mover_cache[1](arr, pr, pl, dr, dl) for arr in self.layers]
                    self._rank_block_map.pop((prev[0], bi), None)
                    self._rank_used_pages[prev[0]].discard(prev[1])
                self._block_loc_map[bi] = (r, lp)
                loc_row.append(lp)
            local_tables.append(loc_row)
        if self.physical_ranks == 1:
            return [0] * n, [[r * self.pages_per_rank + p for p in row] for r, row in zip(ranks, local_tables)]
        return ranks, local_tables

    def free_blocks(self, block_ids: Sequence[int]) -> None:
        for bid in (int(b) for b in block_ids):
            if (loc := self._block_loc_map.pop(bid, None)) is not None:
                self._rank_block_map.pop((loc[0], bid), None)
                self._rank_used_pages[loc[0]].discard(loc[1])
            self._seq_rank_by_root.pop(bid, None)

    def reset_layers(self) -> None:
        import jax
        import jax.numpy as jnp

        phys_p = self.pages_per_rank if self.physical_ranks == self.num_ranks else self.num_ranks * self.pages_per_rank
        alloc = jax.jit(
            lambda: jnp.zeros(
                (self.physical_ranks, phys_p, self.page_size, 2 * self.num_kv_heads, self.head_dim), jnp.bfloat16
            ),
            out_shardings=self.sharding,
        )
        self.layers = [alloc() for _ in range(self.num_layers)]
        self._seq_rank_by_root: Dict[int, int] = {}
        self._rank_block_map: Dict[Tuple[int, int], int] = {}
        self._block_loc_map: Dict[int, Tuple[int, int]] = {}
        self._rank_next_page: List[int] = [0] * self.num_ranks
        self._rank_used_pages: List[set] = [set() for _ in range(self.num_ranks)]

    def remap_to_mesh(self, mesh: Any, *, outer_axis: Optional[str], tp_axis: Optional[str]) -> None:
        import jax
        import jax.numpy as jnp
        from jax.sharding import PartitionSpec as P

        want_phys = self.num_ranks if (outer_axis is not None and self.num_ranks > 1) else 1
        eff_outer = outer_axis if want_phys > 1 else None
        new_pspec = P(eff_outer, None, None, tp_axis, None)
        if new_pspec == self.pspec and mesh == self.mesh and want_phys == self.physical_ranks:
            return
        phys_p = self.pages_per_rank if want_phys == self.num_ranks else self.num_ranks * self.pages_per_rank
        shape = (want_phys, phys_p, self.page_size, 2 * self.num_kv_heads, self.head_dim)
        sh = spmd_mesh.make_sharding(mesh, tuple(new_pspec))
        self.mesh = mesh
        self.pspec = new_pspec
        self.sharding = sh
        self.outer_axis = eff_outer
        self.tp_axis = tp_axis
        self.physical_ranks = want_phys
        self.layers = [spmd_mesh.put_to_target(jax, jnp.asarray(l).reshape(shape), sh) for l in self.layers]


class SpmdStepExecutor:
    """Shared SPMD mesh, bucket selection, compiled-step cache, and AOT dispatch helper."""

    def __init__(
        self, plan: SpmdPlanSpec, cfg_map: Optional[Mapping[str, Any]] = None, *, devices: Optional[Sequence[Any]] = None,
        compile_cache_mgr: Optional[compile_cache.CompileCacheManager] = None,
        aot_dispatcher: Optional[aot_compile.AotDispatcher] = None,
    ) -> None:
        self.plan, self.cfg_map, self.compile_cache = plan, dict(cfg_map or {}), compile_cache_mgr
        self.aot = (
            aot_dispatcher
            if aot_dispatcher is not None
            else (aot_compile.AotDispatcher() if aot_compile.aot_dispatch_enabled(self.cfg_map).value else None)
        )
        self.prefill_mesh = spmd_mesh.build_prefill_mesh(plan.mode, devices)
        self.decode_mesh = spmd_mesh.build_decode_mesh(plan.mode, devices)
        self._step_fns: Dict[Any, Any] = {}

    def pick_prefill_bucket(self, total_tokens: int, *, align: int = 1) -> int:
        return batch_meta.pick_bucket(total_tokens, self.plan.prefill_token_buckets, align=align, label="prefill_tokens")

    def pick_decode_bucket(self, batch_size: int, *, align: int = 1) -> int:
        return batch_meta.pick_bucket(batch_size, self.plan.decode_buckets, align=align, label="decode_batch")

    def get_or_compile(self, key: Any, builder_fn: Callable[[], Any]) -> Any:
        if key in self._step_fns:
            return self._step_fns[key]
        return self._step_fns.setdefault(key, builder_fn())

    def call_step(
        self, key: Any, jitted_fn: Callable[..., Any], head: Tuple[Any, ...], stable: Any, tail: Tuple[Any, ...]
    ) -> Any:
        if self.aot is not None:
            return self.aot.call(key, jitted_fn, head, stable, tail)
        return jitted_fn(*head, stable, *tail)

    def precompile(
        self, entries: List[Tuple[Any, Any, Tuple[Any, ...]]], *, label: str, workers: Optional[int] = None
    ) -> Any:
        n_workers = aot_compile.precompile_workers_from(self.cfg_map) if workers is None else int(workers)
        return aot_compile.precompile_bucket_ladder(entries, workers=n_workers, label=label)

    def state_panel(self) -> Dict[str, Any]:
        m = self.plan.mode
        out = {
            "parallel": self.plan.summary(),
            "tp_size": m.decode_tp_size if m.decode_tp_size > 1 else m.prefill_tp_size,
            "cp_size": m.prefill_cp_size,
            "dp_size": m.decode_dp_size,
            "ep_size": max(m.prefill_ep_size, m.decode_ep_size),
            "enable_cuda_graph": self.plan.enable_cuda_graph,
        }
        return {**out, "aot_dispatch": self.aot.stats()} if self.aot is not None else out


class TpuSpmdRunner(pd_wire.GenericPdKvWireMixin, TpuModelRunnerBase):
    """Canonical reusable SPMD TPU runner base combining mesh, buckets, AOT, async, and multi-tag KV/state wire."""

    name: str = "tpu_spmd_runner"
    decode_buckets: Tuple[int, ...] = ()

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.spmd_plan: Optional[SpmdPlanSpec] = None
        self.spmd_exec: Optional[SpmdStepExecutor] = None
        self._pd_adapter: Optional[pd_wire.PdKvWireAdapter] = None
        self.layers: Tuple[int, ...] = ()
        self.decode_buckets = ()
        self.is_first_stage: bool = True
        self.is_last_stage: bool = True
        self._weights_ready: bool = False

    def load_weight_meta(self, names_and_shapes: List[Any]) -> None:
        del names_and_shapes

    def load_weight_chunk(self, name: str, tensor_bytes: bytes, dtype: str, shape: List[int]) -> None:
        del name, tensor_bytes, dtype, shape

    def load_weight_finish(self) -> None:
        return None

    def release_request(self, request_id: int) -> bool:
        del request_id
        return False

    def init_spmd_runtime(
        self, cfg_map: Optional[Mapping[str, Any]] = None, *, is_moe: bool = True, supports_pp: bool = True,
        num_layers: int = 0, model_dir: str = "", chain_name: str = "spmd_async_chain", pages_per_seq: int = 1,
        num_pages: Optional[int] = None, page_size: Optional[int] = None, capacity: int = 64, row_width: int = 1,
        devices: Optional[Sequence[Any]] = None, require_cp_eq_dp: bool = False,
        reset_fn: Optional[Callable[[List[int]], None]] = None,
    ) -> SpmdStepExecutor:
        cfg = self.config if cfg_map is None else cfg_map
        if devices is not None:
            devs: Optional[List[Any]] = list(devices)
        elif "device_indices" in cfg and cfg["device_indices"] is not None:
            devs = spmd_mesh.select_worker_devices(require_worker_jax(self.name, "init_spmd_runtime").devices(), cfg)
        else:
            devs = None
        plan = resolve_spmd_plan(
            cfg, is_moe=is_moe, supports_pp=supports_pp, num_layers=num_layers,
            visible_devices=(len(devs) if devs else None), require_cp_eq_dp=require_cp_eq_dp,
        )
        self.spmd_plan, self.decode_buckets = plan, plan.decode_buckets
        self.is_first_stage, self.is_last_stage = plan.is_first_stage, plan.is_last_stage
        cc = (
            self._arm_compile_cache(
                model_dir=model_dir or str((cfg["model_path"] if "model_path" in cfg else "") or ""),
                buckets=plan.decode_buckets, pages_per_seq=pages_per_seq, num_layers=num_layers,
                page_size=page_size, num_pages=num_pages, cfg_map=cfg,
            )
            if (model_dir or ("jit_cache_dir" in cfg and cfg["jit_cache_dir"])) else None
        )
        self.spmd_exec = SpmdStepExecutor(plan, cfg, devices=devs, compile_cache_mgr=cc)
        self._init_async_runner(cfg, chain_name=chain_name, capacity=capacity, row_width=row_width, reset_fn=reset_fn)
        return self.spmd_exec

    def register_kv_wire(
        self,
        descriptors: Sequence[pd_wire.TagWireDesc],
        *,
        aliases: Optional[Mapping[str, str]] = None,
        rejected_tags: Optional[Mapping[str, str]] = None,
        default_tag: Optional[str] = None,
        label: Optional[str] = None,
    ) -> pd_wire.PdKvWireAdapter:
        self._pd_adapter = pd_wire.PdKvWireAdapter(
            descriptors, aliases=aliases, rejected_tags=rejected_tags, default_tag=default_tag, label=label or self.name
        )
        return self._pd_adapter

    def _pd_kv_wire_adapter(self) -> pd_wire.PdKvWireAdapter:
        if self._pd_adapter is None:
            raise RuntimeError(f"{self.name} KV wire adapter not initialized")
        return self._pd_adapter

    def parse_forward_front(
        self, inputs: Mapping[str, Any], *, reorder_decode_first: bool = False
    ) -> Tuple[batch_meta.ForwardFront, Optional[List[int]], List[int]]:
        raw_cu = (
            inputs[INPUT_CU_SEQLENS]
            if (INPUT_CU_SEQLENS in inputs and inputs[INPUT_CU_SEQLENS] is not None)
            else inputs["cu_q_lens"]
        )
        cu_orig = [int(x) for x in raw_cu]
        raw_seq = (
            inputs[INPUT_SEQ_LENS]
            if (INPUT_SEQ_LENS in inputs and inputs[INPUT_SEQ_LENS] is not None)
            else (inputs["kv_lens"] if "kv_lens" in inputs else [])
        )
        seq_lens = [int(x) for x in raw_seq]
        bt = [[int(b) for b in row] for row in inputs[INPUT_BLOCK_TABLES]]
        q_lens = (
            [int(q) for q in inputs[INPUT_Q_LENS]]
            if (INPUT_Q_LENS in inputs and inputs[INPUT_Q_LENS] is not None)
            else [cu_orig[i + 1] - cu_orig[i] for i in range(len(seq_lens))]
        )
        raw_ids = resolve_runner_input_ids(self, inputs)
        tok_ids = [int(x) for x in (raw_ids if raw_ids is not None else [0] * cu_orig[-1])]
        pos = (
            [int(x) for x in inputs[INPUT_POSITIONS]]
            if (INPUT_POSITIONS in inputs and inputs[INPUT_POSITIONS] is not None)
            else batch_meta.infer_positions(cu_orig, seq_lens)
        )
        order = batch_meta.decode_first_order(q_lens) if reorder_decode_first else None
        cu_eff = cu_orig
        if order is not None:
            r_idx = [r for s in order for r in range(cu_orig[s], cu_orig[s + 1])]
            tok_ids = [tok_ids[r] for r in r_idx]
            pos = [pos[r] for r in r_idx]
            seq_lens = [seq_lens[s] for s in order]
            bt = [bt[s] for s in order]
            q_lens = [q_lens[s] for s in order]
            cu_eff = [0]
            for q in q_lens:
                cu_eff.append(cu_eff[-1] + q)
        mode = str(
            (inputs[INPUT_MODE] if INPUT_MODE in inputs else None)
            or (MODE_DECODE if (all(q == 1 for q in q_lens) or bool(INPUT_IS_TARGET_VERIFY in inputs and inputs[INPUT_IS_TARGET_VERIFY])) else MODE_PREFILL)
        ).lower()
        return (
            batch_meta.ForwardFront(dict(inputs), mode, tok_ids, pos, cu_eff, seq_lens, bt, q_lens, len(seq_lens), len(tok_ids)),
            order,
            cu_orig,
        )

    def resolve_tail_blocks(
        self, inputs: Mapping[str, Any], tags: Sequence[str], num_seqs: int
    ) -> Dict[str, List[Optional[int]]]:
        return {tag: [batch_meta.cache_block_tail(inputs, tag, i) for i in range(num_seqs)] for tag in tags}

    def finish_forward_resp(
        self, resp: Dict[str, Any], order: Optional[Sequence[int]], orig_cu: Sequence[int], inputs: Mapping[str, Any]
    ) -> Dict[str, Any]:
        out = batch_meta.unpermute_wire_resp(resp, order, orig_cu) if order is not None else resp
        has_aux = AUX_HIDDEN_STATES_KEY in inputs and inputs[AUX_HIDDEN_STATES_KEY] is not None
        if has_aux and AUX_HIDDEN_STATES_KEY not in out:
            return {**out, AUX_HIDDEN_STATES_KEY: inputs[AUX_HIDDEN_STATES_KEY]}
        return out

    def ensure_stage_future_map(self) -> Any:
        sh = spmd_mesh.make_sharding(self.spmd_exec.decode_mesh, ()) if self.spmd_exec is not None else None
        return self.ensure_future_token_map(sh)

    def update_future_map_greedy(
        self, hidden_dev: Any, lm_head: Any, inputs: Mapping[str, Any], num_seqs: int, *,
        sharding_or_device: Any = None, next_token_ids: Any = None, chunk_rows: int = 4096,
        align_hidden: bool = True, update_fn: Optional[Callable[..., Any]] = None, buckets: Optional[Sequence[int]] = None,
    ) -> Any:
        """On-device compiled greedy argmax -> future-token map update with zero host syncs."""
        return update_future_map_greedy(
            self, hidden_dev, lm_head, inputs, num_seqs, sharding_or_device=sharding_or_device,
            next_token_ids=next_token_ids, chunk_rows=chunk_rows, align_hidden=align_hidden,
            update_fn=update_fn, buckets=buckets,
        )

    def prewarm_sampling_and_future_map(
        self, buckets: Optional[Sequence[int]] = None, *, lm_head: Any = None, hidden_size: Optional[int] = None,
        sharding_or_device: Any = None, hidden_sharding: Any = None, chunk_rows: int = 4096,
        resolve_buckets: Optional[Sequence[int]] = None, warm_rows: bool = False,
        hidden_dtypes: Optional[Sequence[Any]] = None, prewarm_pad_rows: bool = False,
    ) -> Tuple[int, ...]:
        """Pre-warm bucketed greedy sampling, future-token map updates, and input token resolution."""
        return prewarm_sampling_and_future_map(
            self, buckets, lm_head=lm_head, hidden_size=hidden_size, sharding_or_device=sharding_or_device,
            hidden_sharding=hidden_sharding, chunk_rows=chunk_rows, resolve_buckets=resolve_buckets,
            warm_rows=warm_rows, hidden_dtypes=hidden_dtypes, prewarm_pad_rows=prewarm_pad_rows,
        )

    def base_state_panel(self, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "runner": self.name,
            "model_path": (self.config["model_path"] if "model_path" in self.config else None),
            "page_size": self.page_size,
            "weights_ready": bool(self._weights_ready),
            "layers": list(self.layers),
            "stage_first": bool(self.is_first_stage),
            "stage_last": bool(self.is_last_stage),
            "pp_size": int((self.config["pp_size"] if "pp_size" in self.config else 1) or 1),
            "pp_rank": int((self.config["pp_rank"] if "pp_rank" in self.config else 0) or 0),
            **(self.spmd_exec.state_panel() if self.spmd_exec is not None else {}),
            **(dict(extra) if extra else {}),
        }
        self._compile_cache_state_panel(out)
        self._async_state_panel(out)
        return out


def resolve_future_map_buckets(runner: Any, buckets: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
    if buckets is not None:
        vals = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        if vals:
            return vals
    runner_dir = dir(runner)
    if "spmd_plan" in runner_dir and runner.spmd_plan is not None and runner.spmd_plan.decode_buckets:
        return tuple(int(b) for b in runner.spmd_plan.decode_buckets)
    if "decode_buckets" in runner_dir and runner.decode_buckets:
        return tuple(int(b) for b in runner.decode_buckets)
    return _DEF_DECODE_BUCKETS


def _pick_future_bucket(n: int, buckets: Sequence[int]) -> int:
    for b in sorted(int(v) for v in buckets if int(v) > 0):
        if b >= n:
            return b
    p = 1
    while p < n:
        p <<= 1
    return p


def _out_sharding_for(jax: Any, sharding_or_device: Any) -> Any:
    if sharding_or_device is None:
        return None
    if spmd_mesh.is_sharding_target(sharding_or_device):
        return sharding_or_device
    dk = id(sharding_or_device)
    if dk not in _SINGLE_DEV_SHARDING_CACHE:
        _SINGLE_DEV_SHARDING_CACHE[dk] = jax.sharding.SingleDeviceSharding(sharding_or_device)
    return _SINGLE_DEV_SHARDING_CACHE[dk]


def _pad_device_array_to_bucket(jax: Any, arr: Any, bucket: int, *, fill_value: int = 0) -> Any:
    n_cur = int(arr.shape[0])
    if n_cur == bucket:
        return arr
    if n_cur > bucket:
        from rtp_llm.tpu.worker.modules.base import sampling

        return sampling._slice_rows(jax, arr, bucket)
    ck = ("pad_fmap", tuple(int(d) for d in arr.shape), arr.dtype, bucket, int(fill_value))
    if ck not in _PAD_1D_JIT_CACHE:
        import jax.numpy as jnp

        pad_spec = ((0, bucket - n_cur),) + tuple((0, 0) for _ in range(arr.ndim - 1))
        _PAD_1D_JIT_CACHE[ck] = jax.jit(lambda x, _ps=pad_spec, _fv=fill_value: jnp.pad(x, _ps, constant_values=_fv))
    return _PAD_1D_JIT_CACHE[ck](arr)


def _sharding_key(sh: Any) -> Any:
    if sh is None:
        return None
    try:
        hash(sh)
        return sh
    except TypeError:
        return id(sh)


def _pad_2d_to_bucket(jax: Any, arr: Any, bucket: int, *, out_sharding: Any = None) -> Any:
    n_cur = int(arr.shape[0])
    if arr.ndim == 2 and n_cur == bucket:
        return arr
    if arr.ndim == 2 and n_cur > bucket:
        from rtp_llm.tpu.worker.modules.base import sampling

        return sampling._slice_rows(jax, arr, bucket)
    out_sh = _out_sharding_for(jax, out_sharding)
    sh_id = _sharding_key(out_sh)
    ck = ("pad_2d", tuple(int(d) for d in arr.shape), arr.dtype, int(bucket), sh_id)
    if ck not in _PAD_2D_JIT_CACHE:
        import jax.numpy as jnp

        pad_spec = ((0, int(bucket) - n_cur), (0, 0))
        j_fn = lambda x, _ps=pad_spec: jnp.pad(x, _ps)
        _PAD_2D_JIT_CACHE[ck] = jax.jit(j_fn, out_shardings=out_sh) if out_sh is not None else jax.jit(j_fn)
    return _PAD_2D_JIT_CACHE[ck](arr)


def _broadcast_rows_to_width(jax: Any, arr: Any, row_width: int, *, out_sharding: Any = None) -> Any:
    rw = max(1, int(row_width))
    if rw <= 1:
        return arr
    if not pd_wire.is_jax_array(arr):
        import numpy as np

        a_np = np.asarray(arr, dtype=np.int32).reshape(-1)
        return np.broadcast_to(a_np[:, None], (int(a_np.shape[0]), rw))
    out_sh = _out_sharding_for(jax, out_sharding)
    sh_id = _sharding_key(out_sh)
    ck = ("bcast_rows", tuple(int(d) for d in arr.shape), arr.dtype, rw, sh_id)
    if ck not in _BCAST_ROWS_JIT_CACHE:
        import jax.numpy as jnp

        j_fn = lambda x, _rw=rw: jnp.broadcast_to(x[:, None], (int(x.shape[0]), _rw))
        _BCAST_ROWS_JIT_CACHE[ck] = jax.jit(j_fn, out_shardings=out_sh) if out_sh is not None else jax.jit(j_fn)
    return _BCAST_ROWS_JIT_CACHE[ck](arr)


def prewarm_sampling_and_future_map(
    runner: Any,
    buckets: Optional[Sequence[int]] = None,
    *,
    lm_head: Any = None,
    hidden_size: Optional[int] = None,
    sharding_or_device: Any = None,
    hidden_sharding: Any = None,
    chunk_rows: int = 4096,
    resolve_buckets: Optional[Sequence[int]] = None,
    warm_rows: bool = False,
    hidden_dtypes: Optional[Sequence[Any]] = None,
    prewarm_pad_rows: bool = False,
) -> Tuple[int, ...]:
    """Pre-warm ``compiled_greedy_sample_chunked`` and future-map helpers across active buckets."""
    import numpy as np

    jax = require_worker_jax("spmd_runner", "prewarm_sampling_and_future_map")
    import jax.numpy as jnp

    eff_buckets = resolve_future_map_buckets(runner, buckets)
    out_sharding = _out_sharding_for(jax, sharding_or_device)
    ready_vals: List[Any] = []
    if lm_head is not None:
        from rtp_llm.tpu.worker.modules.base import sampling

        lm_arr = jnp.asarray(lm_head)
        h_dim = int(lm_arr.shape[1]) if hidden_size is None else int(hidden_size)
        if hidden_dtypes is not None:
            h_dts = tuple(hidden_dtypes)
        elif lm_arr.dtype in (jnp.bfloat16, jnp.uint16):
            h_dts = (jnp.float32, jnp.bfloat16)
        else:
            h_dts = (jnp.float32,)
        h_target = hidden_sharding if hidden_sharding is not None else out_sharding
        put_target = h_target if h_target is not None else (lm_arr.sharding if lm_arr.committed else None)
        b_set = set(eff_buckets)
        max_pad_b = min(max(eff_buckets), 32) if (prewarm_pad_rows and eff_buckets) else 0
        for h_dt in h_dts:
            for b in eff_buckets:
                dummy_h = jnp.zeros((b, h_dim), dtype=h_dt)
                if put_target is not None:
                    dummy_h = jax.device_put(dummy_h, put_target)
                ready_vals.append(
                    sampling.compiled_greedy_sample_chunked(
                        dummy_h, lm_arr, chunk_rows=chunk_rows, buckets=eff_buckets, out_sharding=out_sharding
                    )
                )
            for n_r in range(1, max_pad_b):
                if n_r in b_set:
                    continue
                b_tgt = _pick_future_bucket(n_r, eff_buckets)
                dummy_nr = jnp.zeros((n_r, h_dim), dtype=h_dt)
                if put_target is not None:
                    dummy_nr = jax.device_put(dummy_nr, put_target)
                ready_vals.append(_pad_2d_to_bucket(jax, dummy_nr, b_tgt, out_sharding=put_target))
    subst = runner.token_substitutor
    if subst is not None and subst.enabled:
        runner.ensure_future_token_map(sharding_or_device)
        rw = int(subst.layout.row_width)
        for b in eff_buckets:
            slots_pad = np.full((b,), -1, dtype=np.int32)
            toks_pad = np.zeros((b,), dtype=np.int32)
            sl_d = (
                spmd_mesh.put_to_target(jax, slots_pad, sharding_or_device)
                if sharding_or_device is not None
                else jnp.asarray(slots_pad, jnp.int32)
            )
            tk_d = (
                spmd_mesh.put_to_target(jax, toks_pad, sharding_or_device)
                if sharding_or_device is not None
                else jnp.asarray(toks_pad, jnp.int32)
            )
            ready_vals.append(
                runner.update_device_future_map(sl_d, tk_d, sharding_or_device=sharding_or_device)
                if sharding_or_device is not None
                else runner.update_device_future_map(sl_d, tk_d)
            )
            if (warm_rows or rw > 1) and rw > 1:
                rw_d = _broadcast_rows_to_width(jax, tk_d, rw, out_sharding=out_sharding)
                ready_vals.append(
                    runner.update_device_future_map(sl_d, rw_d, sharding_or_device=sharding_or_device)
                    if sharding_or_device is not None
                    else runner.update_device_future_map(sl_d, rw_d)
                )
        res_buckets = resolve_future_map_buckets(runner, resolve_buckets) if resolve_buckets is not None else eff_buckets
        for rb in res_buckets:
            ids_pad = np.zeros((rb,), dtype=np.int32)
            id_d = (
                spmd_mesh.put_to_target(jax, ids_pad, sharding_or_device)
                if sharding_or_device is not None
                else jnp.asarray(ids_pad, jnp.int32)
            )
            ready_vals.append(runner.resolve_device_input_ids(id_d))
    if ready_vals:
        jax.block_until_ready(ready_vals)
    return eff_buckets


def update_future_map_greedy(
    runner: Any,
    hidden_dev: Any,
    lm_head: Any,
    inputs: Mapping[str, Any],
    num_seqs: int,
    *,
    sharding_or_device: Any = None,
    next_token_ids: Any = None,
    chunk_rows: int = 4096,
    align_hidden: bool = True,
    update_fn: Optional[Callable[..., Any]] = None,
    buckets: Optional[Sequence[int]] = None,
) -> Any:
    """Update ``runner``'s device future-token map from ``next_token_ids`` or compiled greedy argmax (0 host syncs)."""
    n_seq = int(num_seqs)
    if n_seq <= 0:
        return None
    subst = runner.token_substitutor
    if subst is None or not subst.enabled:
        return None
    in_nt = inputs["next_token_ids"] if "next_token_ids" in inputs else None
    raw_nt = next_token_ids if next_token_ids is not None else in_nt
    if raw_nt is None and lm_head is None:
        return None
    import numpy as np

    jax = require_worker_jax("spmd_runner", "update_future_map_greedy")
    eff_buckets = resolve_future_map_buckets(runner, buckets)
    bucket = _pick_future_bucket(n_seq, eff_buckets)
    use_bucket = update_fn is None
    out_sh = _out_sharding_for(jax, sharding_or_device)
    if raw_nt is not None:
        if pd_wire.is_jax_array(raw_nt):
            valid_n = min(n_seq, int(raw_nt.shape[0]))
            nt = _pad_device_array_to_bucket(jax, raw_nt, bucket) if use_bucket else raw_nt
        else:
            nt_raw = np.asarray(raw_nt, dtype=np.int32).reshape(-1)
            valid_n = min(n_seq, int(nt_raw.shape[0]))
            if use_bucket:
                nt_np = np.zeros((bucket,), dtype=np.int32)
                nt_np[:valid_n] = nt_raw[:valid_n]
            else:
                nt_np = nt_raw[:valid_n]
            nt = spmd_mesh.put_to_target(jax, nt_np, sharding_or_device) if sharding_or_device is not None else nt_np
        m = int(nt.shape[0])
    else:
        from rtp_llm.tpu.worker.modules.base import sampling
        from rtp_llm.tpu.worker.modules.speculative.mtp import align_array_to_ref

        h_in = align_array_to_ref(hidden_dev, lm_head, jax) if align_hidden else hidden_dev
        if use_bucket:
            h_rows = int(h_in.shape[0]) if pd_wire.is_jax_array(h_in) or type(h_in).__module__ == "numpy" else n_seq
            if h_rows > bucket and eff_buckets and h_rows <= max(eff_buckets):
                bucket = _pick_future_bucket(max(n_seq, h_rows), eff_buckets)
            elif h_rows > bucket and pd_wire.is_jax_array(h_in):
                h_in = sampling._slice_rows(jax, h_in, bucket)
            if pd_wire.is_jax_array(h_in) and int(h_in.shape[0]) < bucket:
                h_sh = out_sh if out_sh is not None else (h_in.sharding if h_in.committed else None)
                h_in = _pad_2d_to_bucket(jax, h_in, bucket, out_sharding=h_sh)
        elif pd_wire.is_jax_array(h_in) and len(tuple(h_in.devices())) <= 1 and int(h_in.shape[0]) > n_seq:
            h_in = sampling._slice_rows(jax, h_in, n_seq)
        ids = sampling.compiled_greedy_sample_chunked(
            h_in,
            lm_head,
            chunk_rows=chunk_rows,
            buckets=eff_buckets,
            out_sharding=out_sh,
        )
        if use_bucket:
            valid_n = min(n_seq, int(ids.shape[0]))
            nt = _pad_device_array_to_bucket(jax, ids, bucket)
            m = int(nt.shape[0])
        else:
            nt = sampling._slice_rows(jax, ids, n_seq) if int(ids.shape[0]) != n_seq else ids
            valid_n = n_seq
            m = n_seq
    if valid_n <= 0 or m <= 0:
        return None
    has_req_slots = MTP_INPUT_REQUEST_SLOTS in inputs and inputs[MTP_INPUT_REQUEST_SLOTS] is not None
    raw_slots = (
        inputs[MTP_INPUT_REQUEST_SLOTS] if has_req_slots
        else (inputs["slot_indices"] if "slot_indices" in inputs else None)
    )
    if use_bucket:
        slots_np = np.full((bucket,), -1, dtype=np.int32)
        if raw_slots is None:
            slots_np[:valid_n] = np.arange(valid_n, dtype=np.int32)
        else:
            src_slots = np.asarray(raw_slots, dtype=np.int32).reshape(-1)[:valid_n]
            slots_np[: len(src_slots)] = src_slots
    else:
        slots_np = (
            np.arange(m, dtype=np.int32)
            if raw_slots is None
            else np.asarray(raw_slots, dtype=np.int32).reshape(-1)[:m]
        )
    slots_in = spmd_mesh.put_to_target(jax, slots_np, sharding_or_device) if sharding_or_device is not None else slots_np
    if sharding_or_device is not None:
        runner.ensure_future_token_map(sharding_or_device)
    if update_fn is not None:
        return update_fn(slots_in, nt)
    rw = int(subst.layout.row_width)
    nt_upd = _broadcast_rows_to_width(jax, nt, rw, out_sharding=out_sh) if rw > 1 else nt
    if sharding_or_device is not None:
        return runner.update_device_future_map(slots_in, nt_upd, sharding_or_device=sharding_or_device)
    return runner.update_device_future_map(slots_in, nt_upd)
