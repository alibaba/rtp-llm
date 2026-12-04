# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next SPMD Prefill executor (CP+EP / TP+EP sharded-pool zero-recompile AOT)."""
from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import (
    ZeroRecompileGuard,
    ZeroRecompileReport,
    build_prefill_contract_spec,
)
from rtp_llm.tpu.worker.modules.base import multimodal, ple as ple_mod
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.runtime import aot_compile, async_chain, layer_compile, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, spec_bind as sbind
from rtp_llm.tpu.worker.weights.peer_clone import SpmdScanWeightsPack

from . import pool_sharding, prefill_scan_weights, prefix_ckpt, qsa_ops, qsa_paged_attn, tp_dense_sharding, warmup_plan
from .batch_types import (
    PleLayerWeights,
    SegmentBatch,
    _f8_pair_1l,
    _np,
    _ple_meta_of,
    _ple_scale_of,
    _qwen38_tpu_step_opts,
    hc_final_mix,
    moe_forward_qwen38,
    ple_batch_token_ids,
    slice_batch_mm_fields,
)
from .config import Qwen38FlashNextConfig, SpmdPrefillError
from .pools_store import sync_device_pools
from .weights_pools import build_spmd_scan_weights, share_scan_cache_for_prefill, validate_scan_build_layers

DEFAULT_PREFILL_Q_BUCKETS: Tuple[int, ...] = (512, 1024, 2048, 4096)


def _align_to(x: int, a: int) -> int:
    return ((int(x) + int(a) - 1) // int(a)) * int(a)


def _validate_topology(cfg: Qwen38FlashNextConfig, cp_sz: int, tp_sz: int, ep_sz: int) -> None:
    if cp_sz > 1 and tp_sz > 1 and ep_sz > 1:
        raise SpmdPrefillError(f"unsupported 3D cp_tp_ep prefill (cp={cp_sz}, tp={tp_sz}, ep={ep_sz})")
    if cp_sz > 1 and int(cfg.linear_num_value_heads) % cp_sz != 0:
        raise SpmdPrefillError(f"CP+EP requires linear_num_value_heads % cp={cp_sz} == 0")
    if tp_sz > 1 and (int(cfg.num_attention_heads) % tp_sz != 0 or int(cfg.linear_num_value_heads) % tp_sz != 0):
        raise SpmdPrefillError(f"TP requires heads divisible by tp={tp_sz}")
    if ep_sz > 1 and int(cfg.num_experts) % ep_sz != 0:
        raise SpmdPrefillError(f"EP requires num_experts % ep={ep_sz} == 0")


_conv1d_halo_cp_silu = qsa_ops._conv1d_halo_cp_silu
_gdn_spmd_forward = qsa_ops.gdn_spmd_forward_with_taps


def _raw_ple_mode(tbl: Any) -> Optional[str]:
    if type(tbl) is ple_device.PleTableDevice:
        return None if any(s is None for s in tbl.shards) else tbl.ple_dtype
    if type(tbl) is ple_device.PleTableMmap:
        return tbl.ple_dtype
    return None


def _prepare_ple_host(ex: Any, batch: Any, t_pad: int, slots: Sequence[int]) -> Any:
    np = _np()
    jax, jnp, plyrs, tr = ex._jax, ex._jnp, ex._ple_layers, len(batch.token_ids)
    _pfx = lambda sl, fresh=True: None if fresh else (np.asarray(h, dtype=np.int64) if (int(sl) in ex._history and (h := ex._history[int(sl)])) else None)
    if plyrs:
        ple_toks = ple_batch_token_ids(batch, ex.cfg.eos_token_id)
        metas = [_ple_meta_of(ex._layers[l].ple_lookup) for l in plyrs]
        modes = [_raw_ple_mode(m[0]) if m is not None else None for m in metas]
        use_u8, use_u16 = all(mode == "F8_E4M3" for mode in modes), all(mode == "BF16" for mode in modes)
        if use_u8 or use_u16:
            ph = np.zeros((len(plyrs), t_pad, int(ex.cfg.ple_embed_dim)), np.uint16 if use_u16 else np.uint8)
            for pi, (l, m) in enumerate(zip(plyrs, metas)):
                hids = ple_mod.batch_ple_hash_ids(ex._layers[l].ple_lookup, ple_toks, batch.cu_q, batch.seq_lens, slots, _pfx)
                ph[pi, :tr] = (m[0].raw_rows_u16(hids.reshape(-1)) if use_u16 else m[0].raw_rows_u8(hids.reshape(-1))).reshape(tr, -1)
        else:
            pa, w0 = np.zeros((len(plyrs), t_pad, int(ex.cfg.ple_embed_dim)), np.float32), ex._layers[plyrs[0]].ple
            for pi, l in enumerate(plyrs):
                pa[pi, :tr] = ple_mod.batch_ple_lookup(ex._layers[l].ple_lookup, ple_toks, batch.cu_q, batch.seq_lens, slots, _pfx)
            try:
                ph = pa.astype(np.dtype(jnp.bfloat16)) if (type(w0) is PleLayerWeights and jnp.asarray(w0.key_proj).dtype != jnp.float32) else pa
            except TypeError:
                ph = pa
    else:
        ph = np.zeros((1,), np.float32)
    if ex._pool_ax is not None and plyrs:
        sh = ph.reshape(len(plyrs), ex._pool_n, t_pad // ex._pool_n, -1)
        arr = sh.reshape(ex._pool_n, 1, t_pad // ex._pool_n, -1) if len(plyrs) == 1 else np.ascontiguousarray(sh.transpose(1, 0, 2, 3))
        return spmd_mesh.put_host_array_to_global_sharding(jax, arr, arr.shape, ex._sharding_tok)
    arr_np = np.ascontiguousarray(ph)
    return spmd_mesh.put_host_array_to_global_sharding(jax, arr_np, arr_np.shape, ex._sharding_repl)


class Qwen38SpmdPrefill:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, weights: Any, store: Any, spmd_cfg: Any, *,
        devices: Optional[Sequence[Any]] = None, gmm_fn: Any = None, aot_dispatcher: Any = None,
        history: Optional[Dict[int, List[int]]] = None, dense_fp8_weights: Optional[bool] = None,
        prefix_ckpt_store: Any = None, tap_spec: Any = None,
        on_scan_pack_built: Optional[Callable[[SpmdScanWeightsPack, Sequence[Any]], bool]] = None,
        drop_scan_cache: Optional[bool] = None, keep_scanned_layer_w: Optional[bool] = None,
    ) -> None:
        self.cfg, self.weights, self.store, self.spmd_cfg = cfg, weights, store, spmd_cfg
        jax, lax, jnp = sbind.require_worker_jax()
        self._jax, self._lax, self._jnp, self._gmm_fn = jax, lax, jnp, gmm_fn
        devs = list(devices) if devices is not None else list(jax.devices())
        self._cp_sz, self._tp_sz, self._ep_sz = max(1, int(spmd_cfg.prefill_cp_size)), max(1, int(spmd_cfg.prefill_tp_size)), max(1, int(spmd_cfg.prefill_ep_size))
        _validate_topology(cfg, self._cp_sz, self._tp_sz, self._ep_sz)
        if len(devs) < (need := self._cp_sz * self._tp_sz):
            raise SpmdPrefillError(f"SPMD prefill requires {need} devices, saw {len(devs)}")
        self._mode_cfg = spmd_cfg.mode_cfg if spmd_cfg.mode_cfg is not None else spmd_mesh.resolve_parallel_mode(
            {"prefill_parallel_mode": spmd_cfg.prefill_mode, "decode_parallel_mode": "tp" if self._tp_sz > 1 else "single", "cp_size": self._cp_sz, "tp_size": self._tp_sz, "ep_size": self._ep_sz},
            is_moe=True, supports_pp=False, visible_devices=len(devs),
        )
        self._mesh = spmd_mesh.build_prefill_mesh(self._mode_cfg, devs)
        from jax.sharding import NamedSharding, PartitionSpec as P

        self._P = P
        self._pool_ax = "cp" if self._cp_sz > 1 else ("tp" if self._tp_sz > 1 else None)
        self._pool_n = self._cp_sz * self._tp_sz
        self._is_tp_sp = bool(self._tp_sz > 1 and self._cp_sz <= 1)
        self._sharding_tok = NamedSharding(self._mesh, P(self._pool_ax, None)) if self._pool_ax else NamedSharding(self._mesh, P())
        self._sharding_1d = NamedSharding(self._mesh, P(self._pool_ax)) if self._pool_ax else NamedSharding(self._mesh, P())
        self._sharding_repl = NamedSharding(self._mesh, P())
        self._aot = aot_dispatcher if aot_dispatcher is not None else (aot_compile.AotDispatcher() if (spmd_cfg.aot_dispatch or spmd_cfg.enable_cuda_graph) else None)
        self._compiled_keys: Set[Tuple[int, bool, bool]] = set()
        self._assert_no_runtime_compile = False
        self._steps, self._runner_pools, self._own_history = 0, None, (history is None)
        self._history: Dict[int, List[int]] = history if history is not None else {}
        self._dense_fp8_weights = dense_fp8_weights
        self._prefix_ckpt_store, self._tap_spec = prefix_ckpt_store, tap_spec
        self._last_tap_future: Any = None
        self._zero_mm_cache: Dict[int, Tuple[Any, Any]] = {}
        self._verified_donated_groups: Set[Any] = set()
        self._compiled_backend_by_key: Dict[Any, str] = {}
        self._warmed_tap_sig: Optional[Tuple[Optional[int], Optional[int]]] = None
        self._warmed_tap_store: Any = None
        self._warmed_tap_spec: Any = None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(
            jax=jax, aot_dispatcher=self._aot, extra_compiler_options=_qwen38_tpu_step_opts(jax, jnp), label="qwen38_prefill",
        )
        self._guard_armed = False
        self._guard_steps = 0
        self._last_guard_report: Optional[ZeroRecompileReport] = None
        self._recompile_guard = ZeroRecompileGuard(
            jax, layer_exec=self._layer_exec, assert_no_runtime_compile=True, label="qwen38_prefill",
        )
        l0 = int(cfg.full_attn_layers[0]) if cfg.full_attn_layers else -1
        self._page_tokens = int(store.qsa_k[l0].shape[1]) if l0 >= 0 else 128
        self._kv_num_blocks = int(store.qsa_k[l0].shape[0]) if l0 >= 0 else max(1, self._pool_n)
        pool_spec = pool_sharding.ShardedPoolSpec(
            pool_axis=self._pool_ax, num_shards=self._pool_n, kv_num_blocks=self._kv_num_blocks,
            state_slots=int(store.state_slots), ple_conv_slots=int(store.ple_conv_slots), page_tokens=self._page_tokens,
        )
        self._slot_meta = pool_spec.slot_meta()
        c_rat = max(1, int(cfg.indexer_compress_ratio))
        pb = max(1, self._page_tokens // c_rat)
        max_pos = int(cfg.max_position_embeddings)
        if str(cfg.rope_parameters["rope_type"] if "rope_type" in cfg.rope_parameters else "default") == "yarn":
            max_pos = max(max_pos, int(float(cfg.rope_parameters["original_max_position_embeddings"]) * float(cfg.rope_parameters["factor"])))
        p_align = max(16, 128 // math.gcd(128, pb))
        max_pos_pages = max(1, -(-max_pos // self._page_tokens))
        if self._kv_num_blocks >= 128:
            max_pos_pages = min(max_pos_pages, self._kv_num_blocks)
        p_max = _align_to(max_pos_pages, p_align)
        self._s_max = max(1, min(8, int(store.state_slots)))
        self._p_max = p_max
        self._qsa_cfg = qsa_paged_attn.QsaPagedAttnConfig(
            num_attention_heads=int(cfg.num_attention_heads), num_key_value_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.head_dim), indexer_n_heads=int(cfg.indexer_n_heads), indexer_head_dim=int(cfg.indexer_head_dim),
            indexer_compress_ratio=c_rat, indexer_block_topk=int(cfg.indexer_block_topk),
            page_tokens=self._page_tokens, p_max=p_max, sm_scale=float(cfg.head_dim) ** -0.5,
        )
        raw_bks = tuple(sorted({int(b) for b in spmd_cfg.prefill_token_buckets if int(b) > 0}))
        self._q_buckets = raw_bks if raw_bks else DEFAULT_PREFILL_Q_BUCKETS
        self._q_chunk = max(self._q_buckets)
        self._contract = build_prefill_contract_spec(
            q_buckets=self._q_buckets, max_model_len=max_pos, page_size=self._page_tokens,
            kv_num_blocks=self._kv_num_blocks, s_max=self._s_max, cp_size=self._cp_sz,
            tp_size=self._tp_sz, p_align=p_align, assert_no_runtime_compile=True,
        )

        emb_raw = weights.embed()
        if self._is_tp_sp and drop_scan_cache is True:
            self._embed_bf16 = None
            self._embed_tp, self._vocab_loc = tp_dense_sharding.shard_embed_vocab_tp(emb_raw, self._mesh, P, self._tp_sz, jax)
        else:
            self._embed_bf16 = spmd_mesh.put_host_array_to_global_sharding(jax, emb_raw, tuple(emb_raw.shape), self._sharding_repl)
            if self._is_tp_sp:
                self._embed_tp, self._vocab_loc = tp_dense_sharding.shard_embed_vocab_tp(emb_raw, self._mesh, P, self._tp_sz, jax)
            else:
                self._embed_tp, self._vocab_loc = self._embed_bf16, int(emb_raw.shape[0])
        self._mixer, self._layers = weights.mixer(), [weights.layer(i) for i in range(cfg.num_hidden_layers)]
        sc = self._scan_pack = self._place_weights()
        drop_sc = bool(on_scan_pack_built(sc, self._layers)) if on_scan_pack_built is not None else (bool(drop_scan_cache) if drop_scan_cache is not None else False)
        self._layer_sigs = tuple((bool(x), bool(y)) for x, y in zip(sc.is_gdn, sc.has_ple))
        self._layer_groups = layer_compile.plan_layer_groups(self._layer_sigs)
        self._head_groups, self._scan_groups, self._tail_groups = prefill_scan_weights.split_longest_scan_groups(self._layer_groups)
        keep_scanned = bool(keep_scanned_layer_w) if keep_scanned_layer_w is not None else (not bool(spmd_cfg.is_pd_prefill) and not drop_sc)
        self._layer_w, self._layer_w_specs, self._scan_w, self._scan_w_specs = prefill_scan_weights.build_prefill_layer_and_scan_weights(
            sc, self._head_groups, self._scan_groups, self._tail_groups,
            mesh=self._mesh, P=P, jax=jax, jnp=jnp,
            drop_scan_stacks=drop_sc, keep_scanned_layer_w=keep_scanned,
        )
        if drop_sc:
            self.weights._spmd_scan_cache = None
            if "dw" in dir(self.weights) and self.weights.dw._prestacked_scan_pack is sc:
                self.weights.dw._prestacked_scan_pack = None
            if self._is_tp_sp and self._embed_bf16 is not None:
                prefill_scan_weights.delete_jax_arrays((self._embed_bf16,))
                self._embed_bf16 = sc.embed_bf16 = None
        self._g_slots, self._q_slots, self._p_slots = (tuple(int(x) for x in sc.g_slots), tuple(int(x) for x in sc.q_slots), tuple(int(x) for x in sc.p_slots))
        self._ple_layers = tuple(sorted(int(l) for l in cfg.ple_layers))
        self._ple_scales, self._ple_dev_shards, self._ple_dev_meta = (), (), ()
        self._grp_slot_meta, self._scan_slot_meta = (), ()
        self.refresh_ple_tables()

    def refresh_ple_tables(self) -> None:
        np, jax = _np(), self._jax
        self._ple_scales = tuple(_ple_scale_of(self._layers[l].ple_lookup) for l in self._ple_layers)
        put_r = lambda a: spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, self._sharding_repl)
        _mk = lambda grps, stack: tuple(
            put_r(np.asarray(vals, dt)) for vals, dt in (
                ([[max(0, self._p_slots[i]) for i in g.layer_indices] for g in grps], np.int32),
                ([[self._ple_scales[self._p_slots[i]] if (0 <= self._p_slots[i] < len(self._ple_scales)) else 1.0 for i in g.layer_indices] for g in grps], np.float32),
                ([[max(0, self._g_slots[i]) for i in g.layer_indices] for g in grps], np.int32),
                ([[max(0, self._q_slots[i]) for i in g.layer_indices] for g in grps], np.int32),
            )
        ) if stack else tuple(
            tuple(put_r(np.asarray(vals, dt)) for vals, dt in (
                ([max(0, self._p_slots[i]) for i in g.layer_indices], np.int32),
                ([self._ple_scales[self._p_slots[i]] if (0 <= self._p_slots[i] < len(self._ple_scales)) else 1.0 for i in g.layer_indices], np.float32),
                ([max(0, self._g_slots[i]) for i in g.layer_indices], np.int32),
                ([max(0, self._q_slots[i]) for i in g.layer_indices], np.int32),
            ))
            for g in grps
        )
        self._grp_slot_meta = _mk(self._head_groups + self._tail_groups, False)
        self._scan_slot_meta = _mk(self._scan_groups, True) if self._scan_groups else ()
        sh_tbl = jax.sharding.NamedSharding(self._mesh, self._P(self._pool_ax)) if self._pool_ax else self._sharding_repl
        shards, metas = [], []
        if self._ple_layers and self._pool_ax is not None:
            for l in self._ple_layers:
                meta = _ple_meta_of(self._layers[l].ple_lookup)
                tbl = meta[0] if meta is not None else None
                sh_arr = tbl.sharded_for_mesh(jax, self._mesh, sh_tbl) if type(tbl) is ple_device.PleTableDevice else None
                if sh_arr is None:
                    shards, metas = [], []
                    break
                shards.append(sh_arr)
                metas.append((int(tbl.rows_per_rank), int(tbl.pack_rows), int(tbl.head_dim), str(tbl.ple_dtype)))
        self._ple_dev_shards, self._ple_dev_meta = tuple(shards), tuple(metas)
        for pk in [k for k in self._layer_exec._jitted if type(k) is tuple and len(k) >= 2 and k[:2] == ("prefill", "ple_lookup")]:
            self._layer_exec._jitted.pop(pk, None)
            self._layer_exec._compiled.pop(pk, None)
            self._layer_exec._donated_keys.pop(pk, None)
            self._layer_exec._launch_counts.pop(pk, None)
            self._layer_exec._compile_secs.pop(pk, None)
            if self._aot is not None:
                self._aot._plans.pop(pk, None)

    def _place_weights(self) -> SpmdScanWeightsPack:
        cached = self.weights._spmd_scan_cache
        if type(cached) is SpmdScanWeightsPack and (reused := share_scan_cache_for_prefill(cached, self._mesh, self._P, self._cp_sz, self._tp_sz, self._ep_sz, self._jax)) is not None:
            if reused.embed_bf16 is not None:
                self._embed_bf16 = reused.embed_bf16
            else:
                reused.embed_bf16 = self._embed_bf16
            return reused
        validate_scan_build_layers(self._layers, SpmdPrefillError, "unstacked MoE buffers released and cached scan pack topology mismatch")
        dense_fp8 = bool(self._dense_fp8_weights) if self._dense_fp8_weights is not None else bool(self.weights.dw.plan.dense_fp8)
        sc = build_spmd_scan_weights(
            self.cfg, self._layers, self._mixer, jax=self._jax, lax=self._lax, jnp=self._jnp, mesh=self._mesh,
            cp_sz=self._cp_sz, tp_sz=self._tp_sz, ep_sz=self._ep_sz, P=self._P, ep_axes=("cp", "tp"), dense_fp8_weights=dense_fp8,
        )
        sc.embed_bf16 = self._embed_bf16
        self.weights._spmd_scan_cache = sc
        return sc

    def join_pending_commit(self) -> None:
        if self._last_tap_future is not None:
            self._last_tap_future.join_pending_commit()
            self._last_tap_future = None
        if self._prefix_ckpt_store is not None and "join_pending_commit" in dir(self._prefix_ckpt_store):
            self._prefix_ckpt_store.join_pending_commit()

    def close(self) -> None:
        self.join_pending_commit()

    def _get_embed_fn(self, t_pad: int) -> Tuple[Tuple[Any, ...], Any]:
        key = ("prefill", "embed", int(t_pad))

        def _build() -> Any:
            jax, jnp, lax, cfg, P, cp_sz = self._jax, self._jnp, self._lax, self.cfg, self._P, self._cp_sz
            is_tp_sp, vloc = self._is_tp_sp, self._vocab_loc
            pool_ax = self._pool_ax
            sh_1 = P(pool_ax) if pool_ax else P()
            sh_t = P(pool_ax, None) if pool_ax else P()
            emb_sp = P("tp", None) if is_tp_sp else P()
            cpm_sp = qsa_ops.QsaCpMeta(P(), P(), P(), P(), P(), P("cp", None), P("cp", None), P(), P(), P(), P(), P(), P(), P(), P("cp")) if cp_sz > 1 else ()

            def _core(ids: Any, pos: Any, rp_t3: Any, sids: Any, val: Any, sts: Any, mm_e: Any, mm_m: Any, emb: Any) -> Tuple[Any, Any]:
                pos, sids, val, sts = (x.reshape(-1) for x in (pos, sids, val, sts))
                if is_tp_sp:
                    x = tp_dense_sharding.tp_sp_embed_lookup(jnp, lax, emb, ids, lax.axis_index("tp"), vloc, "tp")
                else:
                    ids_1d = ids.reshape(-1)
                    x = emb[jnp.clip(ids_1d, 0, max(1, int(emb.shape[0])) - 1)]
                x = jnp.where(mm_m.reshape(-1)[:, None], mm_e.reshape(-1, int(cfg.hidden_size)).astype(x.dtype), x)
                h = jnp.concatenate([x] * cfg.hc_count, -1).astype(jnp.float32)
                if cp_sz <= 1:
                    return h, ()
                return h, qsa_ops._build_cp_meta(jnp, lax, cfg, pos, sids, val, sts, cp_axis="cp", cp_size=cp_sz, rope_pos_l=rp_t3.reshape(-1, 3).T)

            in_sp = (P() if is_tp_sp else sh_1, sh_1, sh_t, sh_1, sh_1, sh_1, sh_t, sh_1, emb_sp)
            return spmd_mesh.shard_map_compat(jax, _core, mesh=self._mesh, in_specs=in_sp, out_specs=(sh_t, cpm_sp))

        return key, self._layer_exec.get_or_build(key, _build)

    def _get_group_fn(
        self, sig: Tuple[Tuple[bool, bool], ...], grp_w_specs: Tuple[Any, ...], t_pad: int, *,
        nb_pad: int, tap_stride: Optional[int] = None, tap_tok: Optional[int] = None, scan_k: int = 1,
    ) -> Tuple[Tuple[Any, ...], Any]:
        sk = int(scan_k)
        key = ("prefill" if sk <= 1 else ("prefill_scan", sk), sig, int(t_pad), int(nb_pad), int(tap_stride or 0), int(tap_tok or 0))

        def _build() -> Any:
            jax, jnp, lax, cfg, P, sc = self._jax, self._jnp, self._lax, self.cfg, self._P, self._scan_pack
            cp_sz, tp_sz, ep_sz, gmm_fn = self._cp_sz, self._tp_sz, self._ep_sz, self._gmm_fn
            ep_ax, c_ep = ("cp" if cp_sz > 1 else "tp"), set(sc.c_ep_set)
            pool_ax, is_tp_sp, slot_meta = self._pool_ax, self._is_tp_sp, self._slot_meta
            qsa_cfg, c_rat = self._qsa_cfg, int(cfg.indexer_compress_ratio)
            c_rb, g_rb, q_rb, p_rb, np_ = sc.c_rb, sc.g_rb, sc.q_rb, sc.p_rb, int(sc.n_ple)
            need_ring_taps = bool(tap_tok is not None and (int(tap_tok) % c_rat) != 0)
            sh_1 = P(pool_ax) if pool_ax else P()
            sh_t = P(pool_ax, None) if pool_ax else P()
            psp = P(pool_ax, None) if (pool_ax and np_ > 0) else P()
            pool_sp = pool_sharding.pool_partition_spec(P, pool_ax)
            cpm_sp = qsa_ops.QsaCpMeta(P(), P(), P(), P(), P(), P("cp", None), P("cp", None), P(), P(), P(), P(), P(), P(), P(), P("cp")) if cp_sz > 1 else ()
            s_max = int(self._s_max)
            st_sp_1 = tuple((((pool_sp,) if ple_on else ()) + ((pool_sp, pool_sp) if gdn_on else (pool_sp, pool_sp, pool_sp, pool_sp, pool_sp, pool_sp))) for gdn_on, ple_on in sig)
            st_sp = (st_sp_1,) * sk if sk > 1 else st_sp_1
            meta_sp = (sh_1, sh_t, sh_1, sh_1, sh_1, psp, cpm_sp, P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P())

            def _body(h: Any, grp_st: Any, grp_w: Any, meta: Any) -> Tuple[Any, Tuple[Any, ...], Any]:
                pos, rp_t3, seq_ids, valid, seq_start, ple_stack, cpm_t, pos_all, seq_all, val_all, rp_all_t3, pt_arr, kv_lens, ob0_arr, c_scal, tr_i32, p_sl_g, p_sc_g, _g_sl_g, _q_sl_g, sts_all, slots_arr = meta
                pos, seq_ids, valid, seq_start = (x.reshape(-1) for x in (pos, seq_ids, valid, seq_start))
                pos_all, seq_all, val_all, sts_all = (x.reshape(-1) for x in (pos_all, seq_all, val_all, sts_all))
                rp_l, rp_all = rp_t3.reshape(-1, 3).T, rp_all_t3.reshape(-1, 3).T
                ple_loc = ple_stack.reshape(ple_stack.shape[1:]) if (pool_ax and np_ > 0) else ple_stack
                rk = lax.axis_index(pool_ax) if pool_ax else jnp.int32(0)
                sl0, prev_i32, n_seq_i32 = c_scal[0], c_scal[1], c_scal[2]
                is_cont = (n_seq_i32 == jnp.int32(1)) & (prev_i32 > jnp.int32(0))
                w_slots = slots_arr if s_max > 1 else sl0
                n_seq_arg = n_seq_i32 if s_max > 1 else None
                ob0_i32 = ob0_arr.reshape(3).astype(jnp.int32)
                cpm = None if cp_sz <= 1 else cpm_t

                def _step_group(hc: Any, st_1: Any, w_1: Any, ps_1: Any, psc_1: Any) -> Tuple[Any, Tuple[Any, ...], Any]:
                    out_st, tap_out_list = [], []
                    for j, (gdn_on, ple_on) in enumerate(sig):
                        wc, wa, wp, wf8c, wf8a = w_1[j]
                        st_j, s_off = st_1[j], 0
                        ahc, mhc, mw, bl = c_rb([wc[k].reshape(wc[k].shape[2:]) if (ep_sz > 1 and k in c_ep) else wc[k] for k in range(len(wc))])
                        ple_out: Tuple[Any, ...] = ()
                        if ple_on and np_ > 0:
                            ple_p, s_off, ps_j = st_j[0], 1, ps_1[j]
                            ple_init = pool_sharding.sharded_slot_read(jnp, lax, ple_p, sl0, rk, slot_meta, pool_ax)
                            inj, pcf, ptaps = qsa_ops.ple_halo_cp_forward_with_taps(
                                jnp, lax, cfg, p_rb(wp), hc, ple_loc[ps_j], valid, seq_start,
                                cp_axis=pool_ax, cp_size=self._pool_n, ple_scale=psc_1[j], conv_init=ple_init, tap_tok=tap_tok,
                                sharded_taps=True, seq_ids=seq_ids, s_max=s_max, n_seq_i32=n_seq_arg,
                            )
                            hc = (hc + inj).astype(jnp.float32)
                            ple_out = (pool_sharding.sharded_slot_write(jnp, ple_p, pcf.astype(ple_p.dtype), w_slots, rk, slot_meta),)
                            if ptaps is not None:
                                tap_out_list.append(ptaps)
                        mx, ia = hyper_conn.hc_before_bf16(jnp, lax, hc, ahc, cfg.hidden_size, cfg.hc_count)
                        if gdn_on:
                            gc_p, gr_p = st_j[s_off], st_j[s_off + 1]
                            init_gc = pool_sharding.sharded_slot_read(jnp, lax, gc_p, sl0, rk, slot_meta, pool_ax)
                            init_gr = pool_sharding.sharded_slot_read(jnp, lax, gr_p, sl0, rk, slot_meta, pool_ax)
                            ao, gcn, grn, gtaps, gctaps = _gdn_spmd_forward(
                                jax, jnp, lax, cfg, g_rb(wa), mx, (val_all if is_tp_sp else valid), (sts_all if is_tp_sp else seq_start),
                                cp_sz=cp_sz, tp_sz=tp_sz, rank=rk, fp8_g=wf8a,
                                seq_ids=(seq_all if is_tp_sp else seq_ids), init_conv=init_gc, init_rec=init_gr, has_init=is_cont,
                                tap_stride_chunks=tap_stride, tap_token_stride=(tap_tok if tap_stride is not None else 0),
                                sharded_taps=True, s_max=s_max, n_seq_i32=n_seq_arg,
                            )
                            if cp_sz > 1 and cpm is not None:
                                if s_max <= 1:
                                    kg = rk == cpm.last_valid_rank
                                    gcn, grn = lax.psum(jnp.where(kg, gcn, jnp.float32(0.0)), "cp"), lax.psum(jnp.where(kg, grn, jnp.float32(0.0)), "cp")
                                else:
                                    gcn = lax.cond(n_seq_i32 > jnp.int32(1), lambda x: x, lambda x: lax.psum(jnp.where(rk == cpm.last_valid_rank, x, jnp.float32(0.0)), "cp"), gcn)
                                    grn = lax.cond(n_seq_i32 > jnp.int32(1), lambda x: x, lambda x: lax.psum(jnp.where(rk == cpm.last_valid_rank, x, jnp.float32(0.0)), "cp"), grn)
                            gc_new = pool_sharding.sharded_slot_write(jnp, gc_p, gcn.astype(gc_p.dtype), w_slots, rk, slot_meta)
                            gr_new = pool_sharding.sharded_slot_write(jnp, gr_p, grn.astype(gr_p.dtype), w_slots, rk, slot_meta)
                            st_upd = ple_out + (gc_new, gr_new)
                            if gtaps is not None:
                                tap_out_list.extend((gtaps, gctaps))
                        else:
                            qk_p, qv_p, qif_p, qis_p, qib_p, qr_p = st_j[s_off : s_off + 6]
                            qw = q_rb(wa)
                            init_ring = pool_sharding.sharded_slot_read(jnp, lax, qr_p, sl0, rk, slot_meta, pool_ax)
                            qres = qsa_ops.qsa_spmd_paged_forward(
                                jax, jnp, lax, cfg, qsa_cfg, qw, mx,
                                qk_p=qk_p, qv_p=qv_p, qi_fp8=qif_p, qi_scale=qis_p, qi_bf16=qib_p, init_ring=init_ring,
                                page_table=pt_arr, kv_lens=kv_lens,
                                pos_l=pos, seq_l=seq_ids, val_l=valid, rope_pos_l=rp_l,
                                pos_all=pos_all, seq_all=seq_all, val_all=val_all, rope_pos_all=rp_all,
                                prev_i32=prev_i32, has_init=is_cont, open_blk_pos0=ob0_i32, tr_i32=tr_i32,
                                cp_axis=("cp" if cp_sz > 1 else None), cp_size=cp_sz,
                                tp_axis=("tp" if is_tp_sp else None), tp_size=tp_sz,
                                pool_rk=rk, slot_meta=slot_meta, nb_pad=nb_pad, fp8_q=wf8a, cp_meta=cpm,
                                ring_tap_tok=(tap_tok if need_ring_taps else None), n_seq_i32=n_seq_arg,
                            )
                            ao, qk_n, qv_n, qif_n, qis_n, qib_n, ring_n = qres[:7]
                            qr_n = pool_sharding.sharded_slot_write(jnp, qr_p, ring_n.astype(qr_p.dtype), w_slots, rk, slot_meta)
                            st_upd = ple_out + (qk_n, qv_n, qif_n, qis_n, qib_n, qr_n)
                            if need_ring_taps:
                                tap_out_list.append(qres[7])
                        hc = hyper_conn.hc_combine_bf16(jnp, hc, ao, ia)
                        mxm, im = hyper_conn.hc_before_bf16(jnp, lax, hc, mhc, cfg.hidden_size, cfg.hc_count)
                        moe_o = moe_forward_qwen38(
                            jax, jnp, lax, cfg, mw.gate, mw.shared, mw.shared_gate, bl.w13_q, bl.w2_q, bl.w13_scale, bl.w2_scale, mxm,
                            ep_axis=ep_ax, ep_size=ep_sz, sharded_tokens=(cp_sz > 1 or tp_sz > 1), gmm_fn=gmm_fn,
                            fp8_sgu=_f8_pair_1l(wf8c, 0), fp8_sdn=_f8_pair_1l(wf8c, 1), quant_mode=bl.quant_mode, phase="prefill",
                            tp_axis=("tp" if is_tp_sp else None), tp_size=tp_sz,
                        )
                        hc = hyper_conn.hc_combine_bf16(jnp, hc, moe_o, im)
                        out_st.append(st_upd)
                    return hc, tuple(out_st), (tuple(tap_out_list) if tap_out_list else ())

                if sk <= 1:
                    return _step_group(h, grp_st, grp_w, p_sl_g, p_sc_g)
                st_stk = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *grp_st)
                h_out, (st_out_stk, tap_out_stk) = lax.scan(
                    lambda hc, xs: (lambda r: (r[0], (r[1], r[2])))(_step_group(hc, xs[0], xs[1], xs[2], xs[3])),
                    h, (st_stk, grp_w, p_sl_g, p_sc_g),
                )
                tap_out = (
                    tuple(jax.tree_util.tree_map(lambda a, _k=k: a[_k], tap_out_stk) for k in range(sk))
                    if tap_out_stk
                    else ()
                )
                return h_out, tuple(jax.tree_util.tree_map(lambda a, _k=k: a[_k], st_out_stk) for k in range(sk)), tap_out

            tap_sp_list: List[Any] = []
            if tap_stride is not None:
                t_loc = int(t_pad) // self._pool_n
                ple_sh_ok = (int(cfg.ple_conv_state_len) > 0 and t_loc >= int(tap_tok or 0) and (t_loc % max(1, int(tap_tok or 1))) == 0) if tap_tok is not None else False
                if cp_sz > 1 and tap_tok is not None:
                    c_sz = next((c for c in (64, 32, 16, 8, 4, 2) if t_loc >= c and (t_loc % c) == 0), max(1, t_loc))
                    nt_cp = t_loc // c_sz
                    ple_t_sp = P("cp") if ple_sh_ok else P()
                    gdn_h_sp = P("cp") if ((tap_tok % c_sz) == 0 and nt_cp >= (tap_tok // c_sz) and (nt_cp % (tap_tok // c_sz)) == 0) else P()
                    gdn_c_sp = P("cp") if (t_loc >= tap_tok and (t_loc % tap_tok) == 0) else P()
                elif is_tp_sp and tap_tok is not None and int(t_pad) >= tap_tok:
                    ple_t_sp, gdn_h_sp, gdn_c_sp = (P("tp") if ple_sh_ok else P()), P(None, "tp"), P()
                else:
                    ple_t_sp, gdn_h_sp, gdn_c_sp = P(), P(), P()
                for gdn_on, ple_on in sig:
                    if ple_on and np_ > 0:
                        tap_sp_list.append(ple_t_sp)
                    if gdn_on:
                        tap_sp_list.extend((gdn_h_sp, gdn_c_sp))
                    elif need_ring_taps:
                        tap_sp_list.append(P())
            tap_sp = (tuple(tap_sp_list),) * sk if (sk > 1 and tap_sp_list) else tuple(tap_sp_list)
            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(sh_t, st_sp, grp_w_specs, meta_sp), out_specs=(sh_t, st_sp, tap_sp))

        return key, self._layer_exec.get_or_build(key, _build, donate_argnums=(1,))

    def _get_final_fn(
        self, t_pad: int, capture_aux: bool, last_only: bool, last_only_sample: Optional[bool] = None,
    ) -> Tuple[Tuple[Any, ...], Any]:
        sample_last = bool(last_only_sample) if (capture_aux and last_only_sample is not None) else (bool(last_only) and not bool(capture_aux))
        key: Tuple[Any, ...] = ("prefill", "final_norm", int(t_pad), bool(capture_aux), bool(sample_last))

        def _build() -> Any:
            jax, jnp, lax, cfg, P, m_rb = self._jax, self._jnp, self._lax, self.cfg, self._P, self._scan_pack.m_rb
            pool_ax, t_loc = self._pool_ax, int(t_pad) // self._pool_n
            sh_t = P(pool_ax, None) if pool_ax else P()

            def _body(h: Any, mfl: Any, lt_idx: Any) -> Tuple[Any, Any]:
                smp = hc_final_mix(jnp, lax, h, m_rb(mfl), cfg.hc_count, cfg.hidden_size)
                if sample_last:
                    ix = lt_idx.reshape(-1).astype(jnp.int32)
                    if pool_ax:
                        rk = lax.axis_index(pool_ax)
                        loc = ix - rk * jnp.int32(t_loc)
                        mine = (ix >= jnp.int32(0)) & (loc >= jnp.int32(0)) & (loc < jnp.int32(t_loc))
                        picked = jnp.where(mine[:, None], smp[jnp.clip(loc, 0, max(0, t_loc - 1))], jnp.float32(0.0))
                        return lax.psum(picked, pool_ax), (h if capture_aux else jnp.zeros((1,), jnp.float32))
                    mine = (ix >= jnp.int32(0)) & (ix < jnp.int32(t_pad))
                    return jnp.where(mine[:, None], smp[jnp.clip(ix, 0, max(0, int(t_pad) - 1))], jnp.float32(0.0)), (h if capture_aux else jnp.zeros((1,), jnp.float32))
                return smp, (h if capture_aux else jnp.zeros((1,), jnp.float32))

            out_sp = (P() if sample_last else sh_t, sh_t if capture_aux else P())
            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(sh_t, self._scan_pack.m_specs, P()), out_specs=out_sp)

        return key, self._layer_exec.get_or_build(key, _build)

    def _get_group_store_state(self, grp: layer_compile.LayerGroupSpec) -> Tuple[Any, ...]:
        st, mesh, pax, jax = self.store, self._mesh, self._pool_ax, self._jax
        al = lambda a: pool_sharding.alias_pool_on_mesh(jax, a, mesh, pax)
        out = []
        for idx in grp.layer_indices:
            gdn_on, ple_on = self._layer_sigs[idx]
            p_t = (al(st.ple_conv[idx]),) if ple_on else ()
            if gdn_on:
                out.append(p_t + (al(st.gdn_conv[idx]), al(st.gdn_recurrent[idx])))
            else:
                out.append(p_t + (al(st.qsa_k[idx]), al(st.qsa_v[idx]), al(st.indexer_fp8[idx]), al(st.indexer_scale[idx]), al(st.indexer[idx]), al(st.ring[idx])))
        return tuple(out)

    def _set_group_store_state(self, grp: layer_compile.LayerGroupSpec, new_st: Tuple[Any, ...]) -> None:
        st = self.store
        for j, idx in enumerate(grp.layer_indices):
            gdn_on, ple_on = self._layer_sigs[idx]
            sj, off = new_st[j], 0
            if ple_on:
                st.ple_conv[idx], off = sj[0], 1
            if gdn_on:
                st.gdn_conv[idx], st.gdn_recurrent[idx] = sj[off], sj[off + 1]
            else:
                st.qsa_k[idx], st.qsa_v[idx], st.indexer_fp8[idx], st.indexer_scale[idx], st.indexer[idx], st.ring[idx] = sj[off : off + 6]

    def _prepare_ple(self, batch: Any, t_pad: int, slots: Sequence[int]) -> Any:
        if not (self._ple_layers and self._ple_dev_shards):
            return _prepare_ple_host(self, batch, t_pad, slots)
        np = _np()
        jax, jnp, tr, n_ple = self._jax, self._jnp, len(batch.token_ids), len(self._ple_layers)
        ple_toks = ple_batch_token_ids(batch, self.cfg.eos_token_id)
        _pfx = lambda sl, fresh=True: None if fresh else (np.asarray(h, dtype=np.int64) if (int(sl) in self._history and (h := self._history[int(sl)])) else None)
        n_h = self._layers[self._ple_layers[0]].ple_lookup.n_heads if "n_heads" in dir(self._layers[self._ple_layers[0]].ple_lookup) else max(1, int(self.cfg.ngram_size) - 1) * int(self.cfg.heads_per_ngram)
        hids_np = np.zeros((n_ple, t_pad, n_h), dtype=np.int32)
        for pi, l in enumerate(self._ple_layers):
            hids_np[pi, :tr] = ple_mod.batch_ple_hash_ids(self._layers[l].ple_lookup, ple_toks, batch.cu_q, batch.seq_lens, slots, _pfx)
        sh_arr = np.ascontiguousarray(hids_np.reshape(n_ple, self._pool_n, t_pad // self._pool_n, n_h).transpose(1, 0, 2, 3))
        hids_d = spmd_mesh.put_host_array_to_global_sharding(jax, sh_arr, sh_arr.shape, self._sharding_tok)
        pk, _ = warmup_plan._get_or_build_ple_fn(self, t_pad)
        return self._layer_exec.call_executable(
            pk, (self._ple_dev_shards, hids_d), aot_head=(), aot_stable=self._ple_dev_shards, aot_tail=(hids_d,),
        )

    def _bucket_for(self, t_real: int) -> int:
        div = max(self._cp_sz, self._tp_sz)
        for b in self._q_buckets:
            if b >= int(t_real) and (b % div) == 0:
                return int(b)
        raise SpmdPrefillError(f"token count {t_real} exceeds max prefill bucket {self._q_buckets[-1]}")

    def _zero_mm(self, t_pad: int) -> Tuple[Any, Any]:
        cached = self._zero_mm_cache[int(t_pad)] if int(t_pad) in self._zero_mm_cache else None
        if cached is not None:
            return cached
        np, jax = _np(), self._jax
        me = np.zeros((t_pad, int(self.cfg.hidden_size)), np.float32)
        mm = np.zeros((t_pad,), bool)
        cached = self._zero_mm_cache[int(t_pad)] = (
            spmd_mesh.put_host_array_to_global_sharding(jax, me, me.shape, self._sharding_tok),
            spmd_mesh.put_host_array_to_global_sharding(jax, mm, mm.shape, self._sharding_1d),
        )
        return cached

    def _active_tap_stride(self) -> Optional[int]:
        if self._prefix_ckpt_store is not None and self._tap_spec is not None and bool(self._tap_spec.enabled):
            return max(1, int(self._tap_spec.gdn_tap_step))
        return None

    def _active_tap_tok(self) -> Optional[int]:
        if self._prefix_ckpt_store is not None and self._tap_spec is not None and bool(self._tap_spec.enabled):
            return max(1, int(self._tap_spec.tap_token_stride))
        return None

    def try_forward(
        self, batch: Any, q_all: Any, slots: Sequence[int], capture_aux: bool = False, *,
        last_only: bool = False, last_only_sample: Optional[bool] = None, return_device: bool = False, crop_device: bool = True,
    ) -> Any:
        del q_all
        return None if (str(batch.mode) != "prefill" or not batch.seq_lens) else self.forward(batch, slots, capture_aux=capture_aux, last_only=last_only, last_only_sample=last_only_sample, return_device=return_device, crop_device=crop_device)

    def forward(
        self, batch: Any, slots: Sequence[int], *, capture_aux: bool = False, last_only: bool = False,
        last_only_sample: Optional[bool] = None, return_device: bool = False, crop_device: bool = True, _is_warmup: bool = False, _reset_tap: bool = True,
    ) -> Any:
        if _reset_tap:
            self._last_tap_future = None
        np = _np()
        if len(batch.seq_lens) > 1:
            groups: List[List[int]] = []
            cur_pack: List[int] = []
            cur_toks = 0
            for s in range(len(batch.seq_lens)):
                lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
                q_s, prev_s = hi - lo, int(batch.seq_lens[s])
                if self._s_max > 1 and prev_s == 0 and q_s <= self._q_chunk:
                    if cur_pack and (len(cur_pack) >= self._s_max or cur_toks + q_s > self._q_chunk):
                        groups.append(cur_pack)
                        cur_pack, cur_toks = [], 0
                    cur_pack.append(s)
                    cur_toks += q_s
                else:
                    if cur_pack:
                        groups.append(cur_pack)
                        cur_pack, cur_toks = [], 0
                    groups.append([s])
            if cur_pack:
                groups.append(cur_pack)
            outs = []
            out_rows_meta: List[Tuple[int, int]] = []
            for idxs in groups:
                slices = [(int(batch.cu_q[s]), int(batch.cu_q[s + 1])) for s in idxs]
                mm_f = slice_batch_mm_fields(batch, slices)
                if len(idxs) == 1:
                    s0, (lo, hi) = idxs[0], slices[0]
                    sub = SegmentBatch(
                        batch.token_ids[lo:hi], batch.positions[lo:hi], (batch.seq_lens[s0],), (hi - lo,),
                        (0, hi - lo), (batch.block_tables[s0],), batch.mode, batch.prefill_chunk_override,
                        rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
                        mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
                        mm_extra_input=mm_f.mm_extra_input,
                    )
                    outs.append(self.forward(sub, [slots[s0]], capture_aux=capture_aux, last_only=last_only, last_only_sample=last_only_sample, return_device=return_device, crop_device=crop_device, _is_warmup=_is_warmup, _reset_tap=False))
                else:
                    toks_p = tuple(t for lo, hi in slices for t in batch.token_ids[lo:hi])
                    pos_p = tuple(p for lo, hi in slices for p in batch.positions[lo:hi])
                    ql_p = tuple(hi - lo for lo, hi in slices)
                    cu_p = [0]
                    for qv in ql_p:
                        cu_p.append(cu_p[-1] + qv)
                    sub = SegmentBatch(
                        toks_p, pos_p, tuple(0 for _ in idxs), ql_p, tuple(cu_p),
                        tuple(batch.block_tables[s] for s in idxs), batch.mode, batch.prefill_chunk_override,
                        rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
                        mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
                        mm_extra_input=mm_f.mm_extra_input,
                    )
                    outs.append(self._forward_single(sub, [slots[s] for s in idxs], capture_aux=capture_aux, last_only=last_only, last_only_sample=last_only_sample, return_device=return_device, crop_device=crop_device, _is_warmup=_is_warmup))
                n_tok_g = sum(hi - lo for lo, hi in slices)
                s_rows = len(idxs) if ((last_only and not capture_aux) or (capture_aux and last_only_sample)) else n_tok_g
                out_rows_meta.append((s_rows, n_tok_g))
            if len(outs) == 1:
                return outs[0]
            if return_device and not crop_device:
                if capture_aux:
                    hf = async_chain.ChunkedTensorFuture([(o[0], (0, sr)) for o, (sr, _) in zip(outs, out_rows_meta)], hidden_size=int(self.cfg.hidden_size))
                    af = async_chain.ChunkedTensorFuture([(o[1], (0, ar)) for o, (_, ar) in zip(outs, out_rows_meta)], hidden_size=int(self.cfg.hc_dim))
                    return hf, af
                return async_chain.ChunkedTensorFuture([(o, (0, sr)) for o, (sr, _) in zip(outs, out_rows_meta)], hidden_size=int(self.cfg.hidden_size))
            if capture_aux:
                h_l = [o[0] for o in outs]
                a_l = [o[1] for o in outs]
                cat_h = np.concatenate if type(h_l[0]) is np.ndarray else self._jnp.concatenate
                cat_a = np.concatenate if type(a_l[0]) is np.ndarray else self._jnp.concatenate
                return cat_h(h_l, 0), cat_a(a_l, 0)
            cat_o = np.concatenate if type(outs[0]) is np.ndarray else self._jnp.concatenate
            return cat_o(outs, 0)
        tr = len(batch.token_ids)
        if tr > self._q_chunk:
            sl0, prev0, bt0 = int(slots[0]), int(batch.seq_lens[0]), batch.block_tables[0]
            last_out = None
            chunks = []
            chunk_lens: List[int] = []
            for lo in range(0, tr, self._q_chunk):
                hi = min(tr, lo + self._q_chunk)
                mm_f = slice_batch_mm_fields(batch, [(lo, hi)])
                sub = SegmentBatch(
                    batch.token_ids[lo:hi], batch.positions[lo:hi], (prev0 + lo,), (hi - lo,),
                    (0, hi - lo), (bt0,), batch.mode, batch.prefill_chunk_override,
                    rope_positions=mm_f.rope_positions, mm_features=mm_f.mm_features,
                    mm_feature_locs=mm_f.mm_feature_locs, text_tokens_mask=mm_f.text_tokens_mask,
                    mm_extra_input=mm_f.mm_extra_input,
                )
                is_last = hi == tr
                res = self._forward_single(
                    sub, sl0, capture_aux=capture_aux, last_only=(last_only and not capture_aux and is_last),
                    last_only_sample=last_only_sample, return_device=return_device, crop_device=crop_device, _is_warmup=_is_warmup,
                )
                if last_only and not capture_aux:
                    last_out = res
                else:
                    chunks.append(res)
                    chunk_lens.append(hi - lo)
            if last_only and not capture_aux:
                return last_out
            if return_device and not crop_device:
                if capture_aux:
                    af = async_chain.ChunkedTensorFuture([(o[1], (0, cl)) for o, cl in zip(chunks, chunk_lens)], hidden_size=int(self.cfg.hc_dim))
                    if last_only_sample:
                        return chunks[-1][0], af
                    hf = async_chain.ChunkedTensorFuture([(o[0], (0, cl)) for o, cl in zip(chunks, chunk_lens)], hidden_size=int(self.cfg.hidden_size))
                    return hf, af
                return async_chain.ChunkedTensorFuture([(c, (0, cl)) for c, cl in zip(chunks, chunk_lens)], hidden_size=int(self.cfg.hidden_size))
            if capture_aux:
                h_parts = [o[0] for o in chunks]
                a_parts = [o[1] for o in chunks]
                cat_a = np.concatenate if type(a_parts[0]) is np.ndarray else self._jnp.concatenate
                if last_only_sample:
                    return h_parts[-1], cat_a(a_parts, 0)
                cat_h = np.concatenate if type(h_parts[0]) is np.ndarray else self._jnp.concatenate
                return cat_h(h_parts, 0), cat_a(a_parts, 0)
            cat_c = np.concatenate if type(chunks[0]) is np.ndarray else self._jnp.concatenate
            return cat_c(chunks, 0)
        return self._forward_single(batch, int(slots[0]), capture_aux=capture_aux, last_only=last_only, last_only_sample=last_only_sample, return_device=return_device, crop_device=crop_device, _is_warmup=_is_warmup)

    def _forward_single(
        self, batch: Any, sls: Any, *, capture_aux: bool = False, last_only: bool = False,
        last_only_sample: Optional[bool] = None, return_device: bool = False, crop_device: bool = True, _is_warmup: bool = False,
    ) -> Any:
        last_only = bool(last_only) and not bool(capture_aux)
        sample_last = bool(last_only_sample) if (capture_aux and last_only_sample is not None) else last_only
        np, jax, cfg, st = _np(), self._jax, self.cfg, self.store
        sl_list = [int(sls)] if type(sls) is int else [int(x) for x in sls]
        n_seq = len(batch.seq_lens)
        sl0, prev = sl_list[0], int(batch.seq_lens[0])
        tr = len(batch.token_ids)
        t_pad = self._bucket_for(tr)
        ids, pos, sids = np.zeros(t_pad, np.int32), np.zeros(t_pad, np.int32), np.zeros(t_pad, np.int32)
        rp_3t, val, sts = np.zeros((3, t_pad), np.int32), np.zeros(t_pad, bool), np.zeros(t_pad, bool)
        ids[:tr] = np.clip(np.asarray(batch.token_ids, np.int64), 0, max(1, int(cfg.vocab_size)) - 1).astype(np.int32)
        pos[:tr] = np.asarray(batch.positions, np.int32)
        pt_np = np.full((self._s_max, self._p_max), -1, dtype=np.int32)
        kv_np = np.zeros((self._s_max,), dtype=np.int32)
        lt_np = np.full((self._s_max,), -1, dtype=np.int32)
        rp_ob0 = np.zeros((3,), dtype=np.int32)
        for s in range(n_seq):
            lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
            qs, prev_s, tabs = hi - lo, int(batch.seq_lens[s]), list(batch.block_tables[s])
            sids[lo:hi], val[lo:hi] = s, True
            if qs > 0 and prev_s == 0:
                sts[lo] = True
            rp_s, ob0_s = st.resolve_seq_rope_positions(batch, s, sl_list[s])
            if s == 0:
                rp_ob0 = ob0_s
            if qs > 0:
                rp_3t[:, lo:hi] = rp_s
                lt_np[s] = hi - 1
            if tabs:
                n_pg = min(self._p_max, len(tabs))
                pt_np[s, :n_pg] = np.asarray(tabs[:n_pg], dtype=np.int32)
            kv_np[s] = prev_s + qs
        put_r = lambda a: spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, self._sharding_repl)
        ids_d = put_r(ids) if self._is_tp_sp else spmd_mesh.put_host_array_to_global_sharding(jax, ids, ids.shape, self._sharding_1d)
        pos_d, sids_d, val_d, sts_d = (spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, self._sharding_1d) for a in (pos, sids, val, sts))
        rp_t3 = np.ascontiguousarray(rp_3t.T)
        rp_t3_d = spmd_mesh.put_host_array_to_global_sharding(jax, rp_t3, rp_t3.shape, self._sharding_tok)
        pos_all_d, sids_all_d, val_all_d, sts_all_d, rp_all_d = put_r(pos), put_r(sids), put_r(val), put_r(sts), put_r(rp_t3)
        if batch.mm_features:
            mm_emb_np, mm_mask_np = multimodal.scatter_mm_slices_np(batch.mm_features, batch.mm_feature_locs, (t_pad,), int(cfg.hidden_size), [(0, tr, (0,))])
            mm_emb_d = spmd_mesh.put_host_array_to_global_sharding(jax, mm_emb_np, mm_emb_np.shape, self._sharding_tok)
            mm_mask_d = spmd_mesh.put_host_array_to_global_sharding(jax, mm_mask_np, mm_mask_np.shape, self._sharding_1d)
        else:
            mm_emb_d, mm_mask_d = self._zero_mm(t_pad)

        c_rat = max(1, int(cfg.indexer_compress_ratio))
        nb_pad = (t_pad // c_rat) + 1
        slots_np = np.full((self._s_max,), -1, dtype=np.int32)
        slots_np[:n_seq] = np.asarray(sl_list, dtype=np.int32)
        scal_d, slots_d = put_r(np.asarray([sl0, prev, n_seq], np.int32)), put_r(slots_np)
        pt_d, kv_d, ob0_d, tr_d = put_r(pt_np), put_r(kv_np), put_r(np.asarray(rp_ob0, np.int32).reshape(3)), put_r(np.asarray(tr, np.int32))
        self._contract.validate_step_bounds(t_pad=t_pad, n_seq=n_seq, p_pages=self._p_max)

        tap_stride, tap_tok = self._active_tap_stride(), self._active_tap_tok()
        ple_on_tpu = bool(self._ple_layers and self._ple_dev_shards)
        if self._assert_no_runtime_compile:
            if self._warmed_tap_sig is not None and (
                (tap_stride, tap_tok) != self._warmed_tap_sig
                or self._prefix_ckpt_store is not self._warmed_tap_store
                or self._tap_spec != self._warmed_tap_spec
            ):
                raise SpmdPrefillError(
                    f"tap config mutated after warmup without re-warmup: warmed={self._warmed_tap_sig!r} active={(tap_stride, tap_tok)!r}"
                )
            grp_keys = [("prefill", g.sig, int(t_pad), int(nb_pad), int(tap_stride or 0), int(tap_tok or 0)) for g in (self._head_groups + self._tail_groups)]
            if self._scan_groups:
                grp_keys.append((("prefill_scan", len(self._scan_groups)), self._scan_groups[0].sig, int(t_pad), int(nb_pad), int(tap_stride or 0), int(tap_tok or 0)))
            need_keys: List[Tuple[Any, ...]] = (
                [("prefill", "embed", int(t_pad))]
                + ([("prefill", "ple_lookup", int(t_pad))] if ple_on_tpu else [])
                + grp_keys
                + [("prefill", "final_norm", int(t_pad), bool(capture_aux), bool(sample_last))]
            )
            for nk in need_keys:
                if nk not in self._layer_exec._jitted:
                    raise SpmdPrefillError(f"runtime compile forbidden after warmup: missing {nk!r}")
            if self._pool_ax is not None and str(jax.default_backend()) == "tpu":
                for gk in grp_keys:
                    b_tag = self._compiled_backend_by_key[gk] if gk in self._compiled_backend_by_key else None
                    if gk not in self._layer_exec._compiled or (b_tag is not None and b_tag != "tpu"):
                        raise SpmdPrefillError(f"runtime compile forbidden after warmup: uncompiled {gk!r}")

        use_guard = bool(self._guard_armed and self._assert_no_runtime_compile and not _is_warmup)
        guard_ctx: Any = self._recompile_guard if use_guard else contextlib.nullcontext()
        taps_by_gdn: Dict[int, Any] = {}
        conv_taps_by_gdn: Dict[int, Any] = {}
        conv_taps_by_ple: Dict[int, Any] = {}
        ring_taps_by_qsa: Dict[int, Any] = {}
        need_ring = bool(tap_tok is not None and (int(tap_tok) % c_rat) != 0)
        with guard_ctx:
            ple_d = self._prepare_ple(batch, t_pad, sl_list)
            ek, _ = self._get_embed_fn(t_pad)
            emb_w = self._embed_tp if self._is_tp_sp else self._embed_bf16
            eh = (ids_d, pos_d, rp_t3_d, sids_d, val_d, sts_d, mm_emb_d, mm_mask_d)
            h, cpm_t = self._layer_exec.call_executable(ek, eh + (emb_w,), aot_head=eh, aot_stable=emb_w, aot_tail=())

            def _verify_donated(gk_v: Any, st_tree: Any, g_args: Any) -> None:
                if gk_v not in self._verified_donated_groups:
                    if self._pool_ax is not None and str(jax.default_backend()) == "tpu":
                        compiled = (self._layer_exec._compiled[gk_v] if gk_v in self._layer_exec._compiled else None) or self._layer_exec.compile_key(gk_v, self._layer_exec._jitted[gk_v], g_args)
                        if compiled is not None and "memory_analysis" in dir(compiled):
                            shard_bytes = sum(int(a.addressable_shards[0].data.nbytes) for a in jax.tree_util.tree_leaves(st_tree) if a.addressable_shards)
                            pool_sharding.verify_donated_alias_bytes(compiled, shard_bytes)
                    self._verified_donated_groups.add(gk_v)

            def _record_taps(grp: layer_compile.LayerGroupSpec, t_seq: Any) -> None:
                if tap_stride is None or not t_seq:
                    return
                t_pos = 0
                for idx in grp.layer_indices:
                    gdn_on, ple_on = self._layer_sigs[idx]
                    if ple_on and int(self._scan_pack.n_ple) > 0:
                        conv_taps_by_ple[int(idx)] = t_seq[t_pos]
                        t_pos += 1
                    if gdn_on:
                        taps_by_gdn[int(idx)] = t_seq[t_pos]
                        conv_taps_by_gdn[int(idx)] = t_seq[t_pos + 1]
                        t_pos += 2
                    elif need_ring:
                        ring_taps_by_qsa[int(idx)] = t_seq[t_pos]
                        t_pos += 1

            def _run_unrolled(grps: Sequence[layer_compile.LayerGroupSpec], metas: Sequence[Any], hc: Any) -> Any:
                for grp, (ps_g, psc_g, gs_g, qs_g) in zip(grps, metas):
                    grp_w, grp_w_sp = tuple(self._layer_w[i] for i in grp.layer_indices), tuple(self._layer_w_specs[i] for i in grp.layer_indices)
                    gk, _ = self._get_group_fn(grp.sig, grp_w_sp, t_pad, nb_pad=nb_pad, tap_stride=tap_stride, tap_tok=tap_tok)
                    grp_st = self._get_group_store_state(grp)
                    grp_args = (hc, grp_st, grp_w, base_meta + (ps_g, psc_g, gs_g, qs_g, sts_all_d, slots_d))
                    _verify_donated(gk, grp_st, grp_args)
                    hc, new_st, tap_out = self._layer_exec.call_executable(gk, grp_args)
                    self._set_group_store_state(grp, new_st)
                    _record_taps(grp, tap_out)
                return hc

            base_meta = (pos_d, rp_t3_d, sids_d, val_d, sts_d, ple_d, cpm_t, pos_all_d, sids_all_d, val_all_d, rp_all_d, pt_d, kv_d, ob0_d, scal_d, tr_d)
            nh = len(self._head_groups)
            h = _run_unrolled(self._head_groups, self._grp_slot_meta[:nh], h)
            if self._scan_groups:
                gk, _ = self._get_group_fn(self._scan_groups[0].sig, self._scan_w_specs, t_pad, nb_pad=nb_pad, tap_stride=tap_stride, tap_tok=tap_tok, scan_k=len(self._scan_groups))
                scan_st = tuple(self._get_group_store_state(g) for g in self._scan_groups)
                ps_s, psc_s, gs_s, qs_s = self._scan_slot_meta
                scan_args = (h, scan_st, self._scan_w, base_meta + (ps_s, psc_s, gs_s, qs_s, sts_all_d, slots_d))
                _verify_donated(gk, scan_st, scan_args)
                h, new_scan_st, scan_taps = self._layer_exec.call_executable(gk, scan_args)
                for k_s, grp in enumerate(self._scan_groups):
                    self._set_group_store_state(grp, new_scan_st[k_s])
                    if scan_taps:
                        _record_taps(grp, scan_taps[k_s])
            if self._tail_groups:
                h = _run_unrolled(self._tail_groups, self._grp_slot_meta[nh:], h)

            lt_d = put_r(lt_np)
            fk, _ = self._get_final_fn(t_pad, capture_aux, last_only, last_only_sample=last_only_sample)
            m_flat = self._scan_pack.m_flat
            smp, aux = self._layer_exec.call_executable(fk, (h, m_flat, lt_d), aot_head=(h,), aot_stable=m_flat, aot_tail=(lt_d,))
        if use_guard:
            self._guard_steps += 1
            self._last_guard_report = self._recompile_guard.report
        ple_toks = ple_batch_token_ids(batch, cfg.eos_token_id)
        keep = int(cfg.ngram_size) - 1
        for s in range(n_seq):
            lo, hi, sl_s = int(batch.cu_q[s]), int(batch.cu_q[s + 1]), sl_list[s]
            st.advance_seq_rope_state(batch, s, sl_s, rp_3t[:, lo:hi], compress_ratio=c_rat)
            if int(batch.seq_lens[s]) == 0:
                self._history[sl_s] = []
            if keep > 0:
                hist = self._history.setdefault(sl_s, [])
                hist.extend(int(t) for t in ple_toks[max(lo, hi - keep) : hi])
                del hist[:-keep]
        if n_seq == 1 and (not _is_warmup) and tap_stride is not None and taps_by_gdn and self._prefix_ckpt_store is not None and batch.block_tables[0]:
            pre_hist_prefix = tuple(self._history[sl0] if sl0 in self._history else ()) if prev > 0 else ()
            step_tok = int(tap_tok) if tap_tok is not None else int(self._tap_spec.tap_token_stride)
            n_taps = min(
                [int(arr.shape[0]) for arr in taps_by_gdn.values()]
                + [int(arr.shape[0]) for arr in conv_taps_by_gdn.values()]
                + ([int(arr.shape[0]) for arr in conv_taps_by_ple.values()] if conv_taps_by_ple else [])
                + ([int(arr.shape[0]) for arr in ring_taps_by_qsa.values()] if ring_taps_by_qsa else []),
                default=0,
            )
            if n_taps > 0 and tr >= step_tok:
                tap_lens = np.arange(prev + step_tok, prev + tr + 1, step_tok, dtype=np.int32)[:n_taps]
                if len(tap_lens) > 0:
                    payload = prefix_ckpt.AsyncTapPayload(
                        gdn_h_taps=taps_by_gdn,
                        gdn_conv_taps=(conv_taps_by_gdn or None),
                        ple_conv_taps=(conv_taps_by_ple or None),
                        qsa_ring_taps=(ring_taps_by_qsa or None),
                        tap_kv_lens=tap_lens,
                    )
                    self._last_tap_future = prefix_ckpt.enqueue_async_tap_save(
                        self._prefix_ckpt_store, list(batch.block_tables[0]), prev, tr, payload, ple_toks,
                        page_size=self._page_tokens, stride_pages=int(self._tap_spec.stride_pages),
                        gdn_layers=tuple(sorted(taps_by_gdn)), ple_layers=self._ple_layers,
                        qsa_layers=tuple(sorted(ring_taps_by_qsa)), ple_keep=max(0, int(cfg.ngram_size) - 1),
                        ple_history_prefix=pre_hist_prefix,
                        mrope_delta=int(st.mrope_delta[sl0]), has_mrope_delta=bool(st.has_mrope_delta[sl0]),
                    )
        self._compiled_keys.add((int(t_pad), bool(capture_aux), bool(last_only)))
        if self._runner_pools is not None:
            sync_device_pools(self._runner_pools, self.store)
        self._steps += 1
        if capture_aux and sample_last:
            from rtp_llm.tpu.worker.modules.base import sampling

            return sampling._slice_rows(jax, smp, n_seq), aux
        if sample_last and not capture_aux:
            from rtp_llm.tpu.worker.modules.base import sampling

            return sampling._slice_rows(jax, smp, n_seq)
        if return_device:
            if not crop_device:
                return (smp, aux) if capture_aux else smp
            return (smp[:tr], aux[:tr]) if capture_aux else smp[:tr]
        smp_np = spmd_mesh.to_host_np(jax, smp)[:tr]
        return (smp_np, spmd_mesh.to_host_np(jax, aux)[:tr]) if capture_aux else smp_np

    def warmup(
        self, buckets: Optional[Sequence[int]] = None, *, capture_aux: Any = False,
        last_only_modes: Sequence[bool] = (False, True), workers: int = 0,
    ) -> List[int]:
        aot_compile.prewarm_tpu_wheel_imports()
        return list(warmup_plan.run_prefill_warmup_plan(
            self, buckets, capture_aux=capture_aux, last_only_modes=last_only_modes, workers=workers,
        ).buckets)

    def stats(self) -> Dict[str, Any]:
        rep = self._last_guard_report
        return {
            "mode": self.spmd_cfg.prefill_mode, "cp_size": self._cp_sz, "tp_size": self._tp_sz, "ep_size": self._ep_sz,
            "q_buckets": list(self._q_buckets), "q_chunk": self._q_chunk,
            "assert_no_runtime_compile": self._assert_no_runtime_compile,
            "steps": self._steps, "compiled": sorted(self._compiled_keys),
            "layer_compile": self._layer_exec.stats(), "aot": self._aot.stats() if self._aot is not None else None,
            "recompile_guard": {
                "armed": bool(self._guard_armed), "checks": int(self._guard_steps),
                "last_passed": None if rep is None else bool(rep.passed),
                "last_executable_delta": 0 if rep is None else int(rep.executable_delta),
                "last_compile_events": 0 if rep is None else (len(rep.compile_events) + len(rep.compile_durations)),
                "ple_on_tpu": bool(self._ple_layers and self._ple_dev_shards),
                "warmed_tap": list(self._warmed_tap_sig) if self._warmed_tap_sig is not None else None,
            },
        }


__all__ = ["DEFAULT_PREFILL_Q_BUCKETS", "Qwen38SpmdPrefill"]
