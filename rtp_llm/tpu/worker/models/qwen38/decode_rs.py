# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S DP+EP decode/verify executor (per-layer compiled, zero-copy KV)."""
from __future__ import annotations

import time
import types
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, ple as ple_mod, rope as rope_mod
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, quant_bind as qbind, spec_bind as sbind

from .batch_types import (
    SegmentBatch,
    _f8_pair_1l,
    _linear,
    _mrope_cos_sin,
    _np,
    _ple_meta_of,
    _qwen38_tpu_step_opts,
    hc_final_mix,
    moe_forward_qwen38,
    slice_batch_mm_fields,
)
from .config import Qwen38FlashNextConfig
from .qsa_ops import _qsa_project
from .rs_layout import (
    _BUCKETS, _PAGE_KINDS, _RS_AXIS, RsAlloc, _RsLayout, _build_stacked_pools,
    _meta_layout, _pack_ple, _pack_rs_meta, _pps_g, _rs_form_ok,
    _slot_rows_of, _smalls, _unstack_pool_to_table, segment_rope_meta,
)
from .rs_rollback import RsVerifyRollback
from .weights_pools import (
    _slice_per_layer_scan_weights, build_spmd_scan_weights, segment_pool_order, share_scan_cache_for_rs,
)


def _gdn_step(
    jax: Any, jnp: Any, lax: Any, cfg: Qwen38FlashNextConfig, wg: Any, mixed: Any, conv_p: Any, rec_p: Any,
    slots: Any, *, b: int, q: int, f8_qz: Any, f8_o: Any, gdn_meta: Any,
) -> Tuple[Any, Any, Any]:
    nk, nv = int(cfg.linear_num_key_heads), int(cfg.linear_num_value_heads)
    dk, dv, ker = int(cfg.linear_key_head_dim), int(cfg.linear_value_head_dim), int(cfg.linear_conv_kernel_dim)
    cdim, vdim = 2 * nk * dk + nv * dv, nv * dv
    if wg.in_proj_qkvz is not None:
        if f8_qz is not None:
            fqz = _linear(lax, jnp, mixed, wg.in_proj_qkvz, f8_qz)
            qkv, zr = fqz[:, :cdim], fqz[:, cdim:]
        else:
            qkv, zr = lin_mod.merged_linear_bf16(mixed, wg.in_proj_qkvz, (cdim, vdim), lax=lax, jnp=jnp)
    else:
        qkv, zr = lin_mod.bf16_dot(mixed, wg.in_proj_qkv, lax=lax, jnp=jnp), lin_mod.bf16_dot(mixed, wg.in_proj_z, lax=lax, jnp=jnp)
    br, ar = (
        lin_mod.merged_linear_bf16(mixed, wg.in_proj_ba, (nv, nv), lax=lax, jnp=jnp) if wg.in_proj_ba is not None
        else (lin_mod.bf16_dot(mixed, wg.in_proj_b, lax=lax, jnp=jnp), lin_mod.bf16_dot(mixed, wg.in_proj_a, lax=lax, jnp=jnp))
    )
    v3 = conv_p.ndim == 3 and int(conv_p.shape[-1]) == cdim
    if gdn_kda.can_use_pallas_gdn_decode(q, conv_p, rec_p, cdim, dk, dv, jax):
        gm = gdn_meta if gdn_meta is not None else gdn_kda.build_gdn_decode_meta(b, jnp, slots=slots)
        core, cn, rn = gdn_kda.gdn_decode_pallas_step(qkv.astype(jnp.float32), br.astype(jnp.float32), ar.astype(jnp.float32), conv_p, rec_p, wg.conv1d, wg.A_log, wg.dt_bias, gm, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, jnp=jnp, v3_layout=v3)
    else:
        core, cn, rn = gdn_kda.gdn_decode_xla_step(qkv, br, ar, conv_p, rec_p, wg.conv1d, wg.A_log, wg.dt_bias, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, q=q, slots=slots, v3_layout=v3, jnp=jnp, lax=lax)
    gn = norms.gated_rms_norm(core.reshape(b * q, nv, dv), zr.reshape(b * q, nv, dv), wg.norm, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    return _linear(lax, jnp, gn.reshape(b * q, vdim), wg.out_proj, f8_o), cn, rn


def _qsa_step(
    jax: Any, jnp: Any, lax: Any, cfg: Qwen38FlashNextConfig, wq: Any, mixed: Any, qk_p: Any, qv_p: Any, qi_p: Any, qr_p: Any, *,
    pos: Any, kvl: Any, pages2: Any, tok_rows: Any, slots: Any, b: int, q: int, nb_max: int, pt: int, pb: int,
    f8_qi: Any, f8_o: Any, rope_pos: Any = None, open_blk_pos0: Any = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    ht, kvh, d, ni, di = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_n_heads), int(cfg.indexer_head_dim)
    c, k_top = int(cfg.indexer_compress_ratio), min(int(cfg.indexer_block_topk), int(nb_max))
    _, q_idx, q_attn, gate, k_n, v_n, r_n = _qsa_project(jax, jnp, lax, cfg, wq, mixed, f8_qi, decode_fp8=True)
    pos_b = pos.reshape(b, q)
    rp_b = rope_pos.reshape(3, b, q) if rope_pos is not None else None
    cq, sq = _mrope_cos_sin(jnp, rp_b if rp_b is not None else pos_b, cfg, is_3d=(rp_b is not None))
    q_idx_r = rope_mod.apply_partial_rope(q_idx.reshape(b, q, ni, di), cq, sq, jnp=jnp)
    q_r = rope_mod.apply_partial_rope(q_attn.reshape(b, q, ht, d), cq, sq, jnp=jnp)
    k_n_rot = rope_mod.apply_partial_rope(k_n.reshape(b, q, kvh, d), cq, sq, jnp=jnp).reshape(b * q, kvh, d)
    kf_p, vf_p = qk_p.reshape(-1, kvh, d).at[tok_rows].set(k_n_rot.astype(qk_p.dtype)), qv_p.reshape(-1, kvh, d).at[tok_rows].set(v_n.astype(qv_p.dtype))
    qk_n, qv_n = kf_p.reshape(qk_p.shape), vf_p.reshape(qv_p.shape)
    now, b0, cap = kvl + q, kvl // c, (q + c - 1) // c
    staged = jnp.concatenate([qr_p[slots].astype(jnp.bfloat16), r_n.reshape(b, q, di).astype(jnp.bfloat16)], axis=1)
    btok = (b0[:, None, None] + jnp.arange(cap, dtype=jnp.int32)[None, :, None]) * c + jnp.arange(c, dtype=jnp.int32)[None, None, :]
    sidx = jnp.clip(jnp.where(btok < kvl[:, None, None], btok - b0[:, None, None] * c, btok - kvl[:, None, None] + c), 0, c + q - 1)
    pooled = norms.zero_centered_rms_norm(
        jnp.mean(jnp.take_along_axis(staged[:, None, :, :], jnp.broadcast_to(sidx[..., None], (b, cap, c, di)), axis=2).astype(jnp.float32), axis=2),
        wq["indexer"]["k_layernorm"], out_dtype=jnp.float32, jnp=jnp, lax=lax,
    )
    bidx = b0[:, None] + jnp.arange(cap, dtype=jnp.int32)[None, :]
    blk_pos = bidx * c
    if rp_b is not None:
        in_step, off_in = (blk_pos >= kvl[:, None]) & (blk_pos < now[:, None]), jnp.clip(blk_pos - kvl[:, None], 0, q - 1)
        pos_step = rp_b[:, jnp.arange(b, dtype=jnp.int32)[:, None], off_in]
        ob0 = open_blk_pos0.reshape(3, b) if open_blk_pos0 is not None else rp_b[:, :, 0]
        cb, sb = _mrope_cos_sin(jnp, jnp.where(in_step[None, :, :], pos_step, ob0[:, :, None]), cfg, is_3d=True)
    else:
        cb, sb = _mrope_cos_sin(jnp, blk_pos, cfg, is_3d=False)
    prot, bf_p = rope_mod.apply_partial_rope(pooled[:, :, None, :], cb, sb, jnp=jnp)[:, :, 0, :], qi_p.reshape(-1, di)
    brows = (pages2[jnp.arange(b, dtype=jnp.int32)[:, None], bidx // pb] * pb + (bidx % pb)).reshape(-1)
    bf_p = bf_p.at[brows].set(jnp.where((((bidx * c + c) <= now[:, None]) & (slots[:, None] > 0)).reshape(-1)[:, None], prot.reshape(-1, di).astype(bf_p.dtype), bf_p[brows]))
    qi_n = bf_p.reshape(qi_p.shape)
    tail = (now // c)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
    tidx = jnp.clip(jnp.where(tail < kvl[:, None], tail - b0[:, None] * c, tail - kvl[:, None] + c), 0, c + q - 1)
    qr_n = qr_p.at[slots].set(jnp.where((tail < now[:, None])[:, :, None], jnp.take_along_axis(staged, jnp.broadcast_to(tidx[..., None], (b, c, di)), axis=1), jnp.zeros((), staged.dtype)).astype(qr_p.dtype))
    q_5d = jnp.asarray(q_r, jnp.bfloat16).reshape(b, q, kvh, ht // kvh, d)
    _sm = lambda a: (e := jnp.exp(a - jnp.max(a, axis=-1, keepdims=True))) / jnp.maximum(jnp.sum(e, axis=-1, keepdims=True), jnp.float32(1e-30))
    if int(nb_max) <= int(cfg.indexer_block_topk):
        w_len = int(pages2.shape[1]) * pt
        kr, vs, tpos = qk_n[pages2].reshape(b, w_len, kvh, d), qv_n[pages2].reshape(b, w_len, kvh, d), jnp.arange(w_len, dtype=jnp.int32)
        ok = (tpos[None, None, :] <= pos_b[:, :, None]) & (tpos[None, None, :] < now[:, None, None])
        attn = jnp.where(ok[:, None, :, None, :], lax.dot_general(q_5d, jnp.asarray(kr, jnp.bfloat16), (((4,), (3,)), ((0, 2), (0, 2))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5), jnp.finfo(jnp.float32).min)
        out = lax.dot_general(_sm(attn).astype(jnp.bfloat16), jnp.asarray(vs, jnp.bfloat16), (((4,), (1,)), ((0, 1), (0, 2))), preferred_element_type=jnp.float32).transpose(0, 2, 1, 3, 4).reshape(b * q, ht * d)
    else:
        ba, off_c = jnp.arange(int(nb_max), dtype=jnp.int32), jnp.arange(c, dtype=jnp.int32)
        sc = jnp.sum(jnp.maximum(lax.dot_general(jnp.asarray(q_idx_r, jnp.bfloat16), bf_p[pages2[:, ba // pb] * pb + (ba % pb)].astype(jnp.bfloat16), (((3,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32), jnp.float32(0.0)), axis=2) * jnp.float32(di ** -0.5)
        tv, order = lax.top_k(jnp.where((ba * c + c - 1)[None, None, :] <= pos_b[:, :, None], sc, jnp.float32(-1e9)), k_top)
        sel = jnp.where(tv > jnp.float32(-1e8), order, jnp.int32(-1))
        st_tok, tt_tok = (sel[..., None] * c + off_c[None, None, None, :]).reshape(b, q, k_top * c), ((pos_b + 1) // c * c)[:, :, None] + off_c[None, None, :]
        ok = jnp.concatenate([((sel[..., None] >= 0) & ((sel[..., None] * c + off_c) <= pos_b[:, :, None, None]) & ((sel[..., None] * c + off_c) < now[:, None, None, None])).reshape(b, q, k_top * c), (tt_tok <= pos_b[:, :, None]) & (tt_tok < now[:, None, None])], axis=-1)
        tok = jnp.where(ok, jnp.concatenate([st_tok, tt_tok], axis=-1), jnp.int32(0))
        pt_ix = pages2[jnp.arange(b, dtype=jnp.int32)[:, None, None], tok // pt] * pt + (tok % pt)
        kr, vs = kf_p[pt_ix], vf_p[pt_ix]
        attn = jnp.where(ok[:, :, None, None, :], lax.dot_general(q_5d, jnp.asarray(kr, jnp.bfloat16), (((4,), (4,)), ((0, 1, 2), (0, 1, 3))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5), jnp.finfo(jnp.float32).min)
        out = lax.dot_general(_sm(attn).astype(jnp.bfloat16), jnp.asarray(vs, jnp.bfloat16), (((4,), (2,)), ((0, 1, 2), (0, 1, 3))), preferred_element_type=jnp.float32).reshape(b * q, ht * d)
    return _linear(lax, jnp, out.astype(jnp.bfloat16) * norms.sigmoid(gate, jnp=jnp).astype(jnp.bfloat16), wq["o_proj"], f8_o), qk_n, qv_n, qi_n, qr_n


def _pack_rs_mm(batch: Any, slots: Sequence[int], layout: _RsLayout, bucket: int, q: int, hidden: int) -> Tuple[Any, Any]:
    if not batch.mm_features:
        return None, None
    b_loc = int(bucket) // int(layout.n)
    placements: List[Tuple[int, int, Tuple[int, ...]]] = []
    for s_i in range(len(batch.seq_lens)):
        r_idx, lane = s_i // b_loc, s_i % b_loc
        slot_r, _ = layout.slot_map[int(slots[s_i])]
        if slot_r != r_idx:
            raise ValueError(f"RS slot_map rank mismatch for slot {int(slots[s_i])}: {slot_r} != {r_idx}")
        placements.append((int(batch.cu_q[s_i]), int(batch.cu_q[s_i + 1]), (r_idx, lane * int(q))))
    return multimodal.scatter_mm_slices_np(
        batch.mm_features, batch.mm_feature_locs, (int(layout.n), b_loc * int(q)), int(hidden), placements,
    )


class Qwen38RegimeSDecode:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, store: Any, weights: Any, ple_prefix_fn: Any, *,
        n: int, kv_num_blocks: int, page_tokens: int, state_slots: int, ple_slots: int, gmm_fn: Any = None,
        ep: bool = True, alloc: bool = False, native_pool: bool = False, moe_chunk: Optional[int] = None,
        buckets: Optional[Sequence[int]] = None, aot_on: bool = False, cuda_graph_on: bool = False,
        devices: Any = None, dense_fp8_weights: Optional[bool] = None,
        ple_history: Optional[Dict[int, List[int]]] = None,
    ) -> None:
        if int(n) < 1:
            raise ValueError(f"Qwen38RegimeSDecode requires n >= 1, got {n}")
        self._cfg, self._store, self._weights, self._ple_prefix = cfg, store, weights, ple_prefix_fn
        if ple_history is not None:
            self._ple_history: Optional[Dict[int, List[int]]] = ple_history
        elif type(ple_prefix_fn) is types.MethodType:
            self._ple_history = ple_prefix_fn.__self__._ple_history
        else:
            self._ple_history = None
        self._n, self._moe_chunk, self._dense_fp8_weights = int(n), moe_chunk, dense_fp8_weights
        self._kv_num_blocks, self._page_tokens = int(kv_num_blocks), int(page_tokens)
        self._state_slots, self._ple_slots, self._pad_page = int(state_slots), int(ple_slots), int(kv_num_blocks) - 1
        self._buckets = tuple(int(b) for b in buckets) if buckets is not None else _BUCKETS
        self._aot_on, self._cuda_graph_on, self._native_pool = (bool(aot_on) or bool(cuda_graph_on)), bool(cuda_graph_on), bool(native_pool)
        self._steps = self._disengages = 0
        self._layout: Optional[_RsLayout] = None
        self._stacked: Optional[Dict[Tuple[str, int], Any]] = None
        self._slot_rows: Optional[List[List[int]]] = None
        self._scan_pack: Optional[Dict[str, Any]] = None
        self._live_map: Dict[int, Tuple[int, int]] = {}
        self._order = segment_pool_order(cfg)
        self._layers = [weights.layer(i) for i in range(cfg.num_hidden_layers)]
        self._embed_f32, self._mixer = weights.embed(), weights.mixer()
        self._ple_layers = tuple(sorted(int(l) for l in cfg.ple_layers))
        self._ple_on_device = self._weights_ready = False
        self._ple_dev_meta: Tuple[Tuple[int, int, int, float, str], ...] = ()
        self._compiled: Dict[Tuple[int, int, int, bool], float] = {}
        self._warmed_keys: List[Tuple[int, int, int, bool]] = []
        self._verify_rb, self._ep_req = RsVerifyRollback(), (bool(ep) and self._n >= 2)
        self._layer_w: Tuple[Any, ...] = ()
        self._layer_w_specs: Tuple[Any, ...] = ()
        self._layer_sigs: Tuple[Tuple[bool, bool], ...] = ()
        self._layer_groups: Tuple[layer_compile.LayerGroupSpec, ...] = ()
        self._p_slots: Tuple[int, ...] = ()
        self._ple_tbls: Tuple[Any, ...] = ()
        self._emb_stable: Any = None
        self._m_flat_stable: Tuple[Any, ...] = ()
        self._group_meta: Tuple[Any, ...] = ()
        sc_c = weights._spmd_scan_cache
        pre_ep = int(sc_c.get("ep_sz", 0)) if (type(sc_c) is dict and sc_c.get("pre_stacked")) else 0
        self._ep_active, self._ep_reason, self._e_total, self._e_l = qbind.resolve_ep_geometry(self._layers, self._n, False, self._ep_req, prestacked_ep_sz=pre_ep)
        jax, lax, jnp = sbind.require_worker_jax()
        from jax.sharding import NamedSharding, PartitionSpec as P

        self._jax, self._xp, self._P, self._put = jax, jnp, P, jax.device_put
        devs = list(devices) if devices is not None else list(jax.devices())
        if len(devs) < self._n:
            raise RuntimeError(f"Qwen38RegimeSDecode needs {self._n} devices, found {len(devs)}")
        self._mesh = spmd_mesh.build_stage_mesh(devs, (self._n,), (_RS_AXIS,))
        self._devices = list(self._mesh.devices.flat)
        self._shard_b, self._repl, self._gmm_fn = NamedSharding(self._mesh, P(_RS_AXIS)), NamedSharding(self._mesh, P()), gmm_fn
        if self._gmm_fn is None and str(jax.default_backend()) == "tpu" and not bool(cfg.is_nvfp4):
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm
            self._gmm_fn = fused_moe_gmm
        self._ep_gmm_fn = qbind.make_ep_gmm(self._gmm_fn, jax, lax, jnp, self._n, self._e_l, is_nvfp4=bool(cfg.is_nvfp4)) if (self._ep_active and self._gmm_fn is not None) else None
        self._aot = aot_compile.AotDispatcher() if self._aot_on else None
        self._alloc = RsAlloc(cfg, store, n=self._n, kv_num_blocks=self._kv_num_blocks, page_tokens=self._page_tokens, state_slots=self._state_slots, buckets=self._buckets) if alloc else None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, extra_compiler_options=_qwen38_tpu_step_opts(jax, jnp), label="qwen38_decode")

    def _store_table(self, key: Tuple[str, int]) -> Dict[int, Any]:
        return self._store._by_kind[key[0]]

    def _effective_buckets(self) -> Tuple[int, ...]:
        return tuple(b for b in self._buckets if b % self._n == 0) or (self._n,)

    def _resolve_ple_dev(self) -> Tuple[bool, Tuple[Any, ...], Tuple[Tuple[int, int, int, float, str], ...]]:
        tbls, meta = [], []
        for lyr in self._ple_layers:
            m = _ple_meta_of(self._layers[lyr].ple_lookup)
            if m is None or type(m[0]) is not ple_device.PleTableDevice or (sh := m[0].sharded_for_mesh(self._jax, self._mesh, self._shard_b)) is None:
                return False, (), ()
            tbls.append(sh)
            meta.append((m[0].rows_per_rank, m[0].pack_rows, m[0].head_dim, float(m[0].scale), str(m[0].ple_dtype)))
        return bool(tbls), tuple(tbls), tuple(meta)

    def ensure_weights_placed(self) -> None:
        if self._weights_ready:
            return
        np, P, sh_c = _np(), self._P, self._weights._spmd_scan_cache
        dense_fp8 = bool(self._dense_fp8_weights) if self._dense_fp8_weights is not None else bool(self._weights.dw.plan.dense_fp8)
        sc = (share_scan_cache_for_rs(sh_c, self, P, _RS_AXIS) if sh_c is not None else None) or build_spmd_scan_weights(
            self._cfg, self._layers, self._mixer, jax=self._jax, lax=self._jax.lax, jnp=self._xp, mesh=self._mesh,
            cp_sz=self._n, tp_sz=1, ep_sz=(self._n if self._ep_active else 1), P=P, ep_axes=(_RS_AXIS, None), dense_fp8_weights=dense_fp8,
        )
        emb = sc["embed_bf16"] if sc.get("embed_bf16") is not None else spmd_mesh.put_host_array_to_global_sharding(self._jax, self._embed_f32, np.shape(self._embed_f32), self._repl, dtype=self._xp.bfloat16)
        self._ple_on_device, self._ple_tbls, self._ple_dev_meta = self._resolve_ple_dev()
        self._scan_pack, self._weights_ready, self._emb_stable, self._m_flat_stable = sc, True, emb, sc["m_flat"]
        self._layer_w, self._layer_w_specs = _slice_per_layer_scan_weights(sc, P)
        self._layer_sigs = tuple((bool(x), bool(y)) for x, y in zip(sc["is_gdn"], sc["has_ple"]))
        self._layer_groups, self._p_slots = layer_compile.plan_layer_groups(self._layer_sigs), tuple(int(x) for x in sc["p_slots"])
        self._rebuild_group_meta()

    def _rebuild_group_meta(self) -> None:
        np, P, gm = _np(), self._P, []
        for grp in self._layer_groups:
            w_l, sp_l, p_geom, p_sls, p_scs = [], [], [], [], []
            for idx in grp.layer_indices:
                _, ple_on = self._layer_sigs[idx]
                ps = self._p_slots[idx] if ple_on else 0
                p_sls.append(ps)
                if ple_on and self._ple_on_device:
                    rpr, pr_k, hd_k, sc_k, pdt_k = self._ple_dev_meta[ps]
                    ptbl, ptbl_sp = self._ple_tbls[ps], P(_RS_AXIS)
                    p_geom.append((rpr, pr_k, hd_k, pdt_k))
                    p_scs.append(float(sc_k))
                else:
                    ptbl, ptbl_sp = (), ()
                    p_scs.append(1.0)
                w_l.append(self._layer_w[idx] + (ptbl,))
                sp_l.append(self._layer_w_specs[idx] + (ptbl_sp,))
            ps_arr, psc_arr = np.asarray(p_sls, np.int32), np.asarray(p_scs, np.float32)
            gm.append((tuple(w_l), tuple(sp_l), tuple(p_geom), spmd_mesh.put_host_array_to_global_sharding(self._jax, ps_arr, ps_arr.shape, self._repl), spmd_mesh.put_host_array_to_global_sharding(self._jax, psc_arr, psc_arr.shape, self._repl)))
        self._group_meta = tuple(gm)

    def refresh_ple_tables(self) -> bool:
        if not self._weights_ready:
            return False
        self._ple_on_device, self._ple_tbls, self._ple_dev_meta = self._resolve_ple_dev()
        self._layer_exec._jitted.clear()
        self._layer_exec._compiled.clear()
        if self._aot_on:
            self._aot = self._layer_exec.aot = aot_compile.AotDispatcher()
        self._rebuild_group_meta()
        return self._ple_on_device

    def scan_pack(self) -> Optional[Dict[str, Any]]:
        return self._scan_pack

    def weights_ready(self) -> bool:
        return bool(self._weights_ready)

    def embed_bf16(self) -> Any:
        return self._emb_stable if self._weights_ready else None

    def _engage(self, layout: _RsLayout) -> None:
        np = _np()
        self._slot_rows, self._layout = _slot_rows_of(layout.slot_map, layout.n), layout
        self._stacked = _build_stacked_pools(
            lambda k, l: self._store._by_kind[k][l], self._order, layout, self._slot_rows, xp=self._xp,
            shard_put=lambda st: spmd_mesh.put_host_array_to_global_sharding(self._jax, st, np.shape(st), self._shard_b),
            native=self._native_pool, jax_mod=self._jax,
        )

    def _get_embed_fn(self, bucket: int, q: int, pps: int, has_fmap: bool = False, has_mm: bool = False) -> Tuple[Tuple[Any, ...], Any]:
        key: Tuple[Any, ...] = ("decode", "embed", int(bucket), int(q), int(pps)) if (not has_fmap and not has_mm) else ("decode", "embed", int(bucket), int(q), int(pps), bool(has_fmap), bool(has_mm))

        def _build() -> Any:
            jax, xp, cfg, P, n = self._jax, self._xp, self._cfg, self._P, self._n
            b_loc, qq, pp, pt, hc, hidden = int(bucket) // n, int(q), int(pps), self._page_tokens, int(cfg.hc_count), int(cfg.hidden_size)

            def _core(meta_s: Any, fmap: Any, mm_e: Any, mm_m: Any, emb_w: Any) -> Any:
                ids = _smalls(xp, meta_s.reshape(-1), b_loc, qq, pp, pt)[0]
                if has_fmap and fmap is not None:
                    ids = xp.where(ids < 0, fmap[xp.minimum(-ids, xp.int32(int(fmap.shape[0]) - 1))], ids)
                x = xp.asarray(emb_w, xp.float32)[xp.clip(ids, 0, max(1, int(emb_w.shape[0])) - 1)]
                if has_mm and mm_e is not None and mm_m is not None:
                    x = xp.where(mm_m.reshape(-1)[:, None], mm_e.reshape(-1, hidden).astype(xp.float32), x)
                return xp.concatenate([x] * hc, axis=-1)

            if has_fmap and has_mm:
                _body, in_sp = (lambda ms, fm, me, mm, ew: _core(ms, fm, me, mm, ew)), (P(_RS_AXIS), P(), P(_RS_AXIS), P(_RS_AXIS), P())
            elif has_fmap:
                _body, in_sp = (lambda ms, fm, ew: _core(ms, fm, None, None, ew)), (P(_RS_AXIS), P(), P())
            elif has_mm:
                _body, in_sp = (lambda ms, me, mm, ew: _core(ms, None, me, mm, ew)), (P(_RS_AXIS), P(_RS_AXIS), P(_RS_AXIS), P())
            else:
                _body, in_sp = (lambda ms, ew: _core(ms, None, None, None, ew)), (P(_RS_AXIS), P())
            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=in_sp, out_specs=P(_RS_AXIS))

        return key, self._layer_exec.get_or_build(key, _build)

    def _build_group_raw(self, sig: Tuple[Tuple[bool, bool], ...], grp_w_specs: Tuple[Any, ...], bucket: int, q: int, pps: int, ple_geom: Tuple[Any, ...]) -> Callable[..., Any]:
        jax, xp, lax, cfg, P, sc, n = self._jax, self._xp, self._jax.lax, self._cfg, self._P, self._scan_pack, self._n
        assert sc is not None
        b_loc, qq, pp, pt = int(bucket) // n, int(q), int(pps), self._page_tokens
        pb, ep_on, c_ep_set = pt // int(cfg.indexer_compress_ratio), int(sc["ep_sz"]) > 1, set(sc["c_ep_set"])
        nb_max, c_rb, g_rb, q_rb, p_rb = pp * pb, sc["c_rb"], sc["g_rb"], sc["q_rb"], sc["p_rb"]
        gmm, ple_on_dev, hidden, hc = (self._ep_gmm_fn if self._ep_active else self._gmm_fn), bool(self._ple_on_device), int(cfg.hidden_size), int(cfg.hc_count)
        ep_ax, ep_sz_v, has_gdn = (_RS_AXIS if self._ep_active else ""), (int(sc["ep_sz"]) if self._ep_active else 1), any(g for g, _ in sig)
        _zf1 = lambda a, sl, fr, bz: a.at[0, sl].set(xp.where(fr.reshape((bz,) + (1,) * (a.ndim - 2)), xp.zeros((), a.dtype), a[0, sl]))
        st_sp = tuple((((P(_RS_AXIS),) if ple_on else ()) + ((P(_RS_AXIS), P(_RS_AXIS)) if gdn_on else (P(_RS_AXIS),) * 4)) for gdn_on, ple_on in sig)
        meta_sp, cpu_scan = (P(_RS_AXIS), P(_RS_AXIS), P(), P()), (str(jax.default_backend()) == "cpu" and b_loc > 1)

        def _body(hc_c: Any, grp_st: Any, grp_w: Any, meta: Any) -> Tuple[Any, Tuple[Any, ...]]:
            meta_s, ple_s, p_sl_g, p_sc_g = meta
            meta_l, ple_all = meta_s.reshape(-1), ple_s.reshape(ple_s.shape[1:])
            _, pos, kvl, pages2, tok_rows, slots, fresh = _smalls(xp, meta_l, b_loc, qq, pp, pt)
            rope_pos, open_blk_pos0 = segment_rope_meta(xp, meta_l, b_loc, qq, pp)

            def _run_layers(hc_in: Any, st_in: Any, pos_i: Any, kvl_i: Any, pg_i: Any, tr_i: Any, sl_i: Any, fr_i: Any, ple_i: Any, rp_i: Any, ob_i: Any, bz: int) -> Tuple[Any, Tuple[Any, ...]]:
                hf = xp.any(fr_i)
                gdn_meta = gdn_kda.build_gdn_decode_meta(bz, xp, slots=sl_i) if (has_gdn and qq == 1) else None
                out_st, p_ord = [], 0
                for j, (gdn_on, ple_on) in enumerate(sig):
                    wc, wa, wp, wf8c, wf8a, ptbl_j = grp_w[j]
                    st_j, s_off = st_in[j], 0
                    a_hc, m_hc, moe_w, b_l = c_rb([wc[k].reshape(wc[k].shape[2:]) if (ep_on and k in c_ep_set) else wc[k] for k in range(len(wc))])
                    ple_out: Tuple[Any, ...] = ()
                    if ple_on:
                        pc_l, s_off, ps = lax.cond(hf, lambda x: _zf1(x, sl_i, fr_i, bz), lambda x: x, st_j[0]), 1, p_sl_g[j]
                        if ple_on_dev:
                            rpr, pr_k, hd_k, pdt_k = ple_geom[p_ord]
                            p_ord += 1
                            pe = ple_device.sharded_ple_lookup_body(xp, lax, ptbl_j, ple_i[ps], p_sc_g[j], rows_per_rank=rpr, pack_rows=pr_k, head_dim=hd_k, axis_name=_RS_AXIS, n_ranks=n, ple_dtype=pdt_k)
                        else:
                            pe = ple_i[ps]
                        hc_in, pc_n = ple_mod.ple_batched_decode_step(xp, lax, cfg, p_rb(wp), hc_in, pe, pc_l[0], sl_i, b=bz, q=qq)
                        ple_out = (pc_n.reshape(pc_l.shape),)
                    mx, inj_a = hyper_conn.hc_before_bf16(xp, lax, hc_in, a_hc, hidden, hc)
                    if gdn_on:
                        gc_l, gr_l = lax.cond(hf, lambda op: (_zf1(op[0], sl_i, fr_i, bz), _zf1(op[1], sl_i, fr_i, bz)), lambda op: op, (st_j[s_off], st_j[s_off + 1]))
                        ao, gc_n, gr_n = _gdn_step(jax, xp, lax, cfg, g_rb(wa), mx, gc_l[0], gr_l[0], sl_i, b=bz, q=qq, f8_qz=_f8_pair_1l(wf8a, 0), f8_o=_f8_pair_1l(wf8a, 1), gdn_meta=gdn_meta)
                        st_upd = ple_out + (gc_n.reshape(gc_l.shape), gr_n.reshape(gr_l.shape))
                    else:
                        qk_l, qv_l, qi_l = st_j[s_off], st_j[s_off + 1], st_j[s_off + 2]
                        qr_l = lax.cond(hf, lambda x: _zf1(x, sl_i, fr_i, bz), lambda x: x, st_j[s_off + 3])
                        ao, qk_n, qv_n, qi_n, qr_n = _qsa_step(
                            jax, xp, lax, cfg, q_rb(wa), mx, qk_l[0], qv_l[0], qi_l[0], qr_l[0],
                            pos=pos_i, kvl=kvl_i, pages2=pg_i, tok_rows=tr_i, slots=sl_i, b=bz, q=qq,
                            nb_max=nb_max, pt=pt, pb=pb, f8_qi=_f8_pair_1l(wf8a, 0), f8_o=_f8_pair_1l(wf8a, 1), rope_pos=rp_i, open_blk_pos0=ob_i,
                        )
                        st_upd = ple_out + (qk_n.reshape(qk_l.shape), qv_n.reshape(qv_l.shape), qi_n.reshape(qi_l.shape), qr_n.reshape(qr_l.shape))
                    hc_in = hyper_conn.hc_combine_bf16(xp, hc_in, ao, inj_a)
                    mx_m, inj_m = hyper_conn.hc_before_bf16(xp, lax, hc_in, m_hc, hidden, hc)
                    moe_o = moe_forward_qwen38(
                        jax, xp, lax, cfg, moe_w.gate, moe_w.shared, moe_w.shared_gate, b_l.w13_q, b_l.w2_q, b_l.w13_scale, b_l.w2_scale, mx_m,
                        ep_axis=ep_ax, ep_size=ep_sz_v, gmm_fn=gmm, fp8_sgu=_f8_pair_1l(wf8c, 0), fp8_sdn=_f8_pair_1l(wf8c, 1),
                        quant_mode=b_l.quant_mode, phase="decode",
                    )
                    hc_in = hyper_conn.hc_combine_bf16(xp, hc_in, moe_o, inj_m)
                    out_st.append(st_upd)
                return hc_in, tuple(out_st)

            if not cpu_scan:
                return _run_layers(hc_c, grp_st, pos, kvl, pages2, tok_rows, slots, fresh, ple_all, rope_pos, open_blk_pos0, b_loc)
            # Scan per-sequence on CPU so XLA:CPU reduction/BF16 tiling is strictly invariant to local batch size b_loc.
            ple_seq = ple_all.reshape(ple_all.shape[0], b_loc, qq, *ple_all.shape[2:]).swapaxes(0, 1) if ple_all.ndim >= 2 else xp.zeros((b_loc, 1), ple_all.dtype)

            def _scan_seq(st_carry: Any, seq_in: Tuple[Any, ...]) -> Tuple[Any, Any]:
                hc_1, pos_1, kvl_1, pg_1, tr_1, sl_1, fr_1, ple_1, rp_1, ob_1 = seq_in
                hc_out, st_out = _run_layers(hc_1, st_carry, pos_1, kvl_1[None], pg_1[None], tr_1, sl_1[None], fr_1[None], ple_1, rp_1[:, None, :], ob_1[:, None], 1)
                return st_out, hc_out

            fin_st, hc_out = lax.scan(_scan_seq, grp_st, (hc_c.reshape(b_loc, qq, -1), pos.reshape(b_loc, qq), kvl, pages2, tok_rows.reshape(b_loc, qq), slots, fresh, ple_seq, rope_pos.swapaxes(0, 1), open_blk_pos0.swapaxes(0, 1)))
            return hc_out.reshape(b_loc * qq, -1), fin_st

        return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(P(_RS_AXIS), st_sp, grp_w_specs, meta_sp), out_specs=(P(_RS_AXIS), st_sp))

    def _get_group_fn(self, sig: Tuple[Tuple[bool, bool], ...], grp_w_specs: Tuple[Any, ...], bucket: int, q: int, pps: int, p_dim: int, s_dim: int, ple_geom: Tuple[Any, ...]) -> Tuple[Tuple[Any, ...], Any]:
        key = ("decode", sig, (int(bucket), int(q), int(pps), int(p_dim), int(s_dim)))
        return key, self._layer_exec.get_or_build(key, lambda: self._build_group_raw(sig, grp_w_specs, bucket, q, pps, ple_geom), donate_argnums=(1,))

    def _get_final_fn(self, bucket: int, q: int, capture_aux: bool) -> Tuple[Tuple[Any, ...], Any]:
        key = ("decode", "final_norm", int(bucket), int(q), bool(capture_aux))

        def _build() -> Any:
            jax, xp, lax, cfg, P, sc = self._jax, self._xp, self._jax.lax, self._cfg, self._P, self._scan_pack
            assert sc is not None
            m_rb, hc, hidden, b_loc, qq = sc["m_rb"], int(cfg.hc_count), int(cfg.hidden_size), int(bucket) // self._n, int(q)
            cpu_scan = str(jax.default_backend()) == "cpu" and b_loc > 1

            def _body(h: Any, m_fl: Any) -> Tuple[Any, Any]:
                mw = m_rb(m_fl)
                mixed = lax.scan(lambda c, h1: (c, hc_final_mix(xp, lax, h1, mw, hc, hidden)), None, h.reshape(b_loc, qq, -1))[1].reshape(b_loc * qq, hidden) if cpu_scan else hc_final_mix(xp, lax, h, mw, hc, hidden)
                return mixed, (h if capture_aux else xp.zeros((1,), xp.float32))

            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(P(_RS_AXIS), sc["m_specs"]), out_specs=(P(_RS_AXIS), P(_RS_AXIS) if capture_aux else P()))

        return key, self._layer_exec.get_or_build(key, _build)

    def _group_state_rs(self, grp: layer_compile.LayerGroupSpec, pools_map: Mapping[Tuple[str, int], Any]) -> Tuple[Any, ...]:
        st_l = []
        for idx in grp.layer_indices:
            gdn_on, ple_on = self._layer_sigs[idx]
            p_t = (pools_map[("ple_conv", idx)],) if ple_on else ()
            st_l.append(p_t + ((pools_map[("gdn_conv", idx)], pools_map[("gdn_recurrent", idx)]) if gdn_on else (pools_map[("qsa_k", idx)], pools_map[("qsa_v", idx)], pools_map[("indexer", idx)], pools_map[("ring", idx)])))
        return tuple(st_l)

    def _put_group_state_rs(self, grp: layer_compile.LayerGroupSpec, out_st: Tuple[Any, ...], pools_map: Dict[Tuple[str, int], Any]) -> None:
        for idx, st_j in zip(grp.layer_indices, out_st):
            gdn_on, ple_on = self._layer_sigs[idx]
            s_off = 0
            if ple_on:
                pools_map[("ple_conv", idx)], s_off = st_j[0], 1
            if gdn_on:
                pools_map[("gdn_conv", idx)], pools_map[("gdn_recurrent", idx)] = st_j[s_off], st_j[s_off + 1]
            else:
                pools_map[("qsa_k", idx)], pools_map[("qsa_v", idx)], pools_map[("indexer", idx)], pools_map[("ring", idx)] = st_j[s_off], st_j[s_off + 1], st_j[s_off + 2], st_j[s_off + 3]

    def _run_whole(
        self, bucket: int, q: int, pps: int, meta_stack: Any, ple_np: Any, *,
        capture_aux: bool = False, future_token_map: Any = None, mm_embeds_stack: Any = None, mm_mask_stack: Any = None,
    ) -> Any:
        np = _np()
        self.ensure_weights_placed()
        assert self._stacked is not None and self._scan_pack is not None
        put_b = lambda a: spmd_mesh.put_host_array_to_global_sharding(self._jax, a, np.shape(a), self._shard_b)
        m_dev, p_dev, t0 = put_b(meta_stack), put_b(ple_np), time.perf_counter()
        p_dim = int(self._stacked[("qsa_k", int(self._cfg.full_attn_layers[0]))].shape[1]) if self._cfg.full_attn_layers else 0
        s_dim = int(self._stacked[next(k for k in self._order if k[0] not in _PAGE_KINDS)].shape[1]) if any(k[0] not in _PAGE_KINDS for k in self._order) else 0
        has_fmap, has_mm = (future_token_map is not None), (mm_embeds_stack is not None and mm_mask_stack is not None)
        ek, _ = self._get_embed_fn(bucket, q, pps, has_fmap=has_fmap, has_mm=has_mm)
        e_head: Tuple[Any, ...] = (m_dev,)
        if has_fmap:
            e_head = e_head + (spmd_mesh.put_host_array_to_global_sharding(self._jax, future_token_map, np.shape(future_token_map), self._repl),)
        if has_mm:
            h = self._layer_exec.call_executable(ek, e_head + (put_b(mm_embeds_stack), put_b(mm_mask_stack), self._emb_stable))
        else:
            h = self._layer_exec.call_executable(ek, e_head + (self._emb_stable,), aot_head=e_head, aot_stable=self._emb_stable, aot_tail=())
        for grp, (grp_w, grp_sp, p_geom, p_sl_g, p_sc_g) in zip(self._layer_groups, self._group_meta):
            gk, _ = self._get_group_fn(grp.sig, grp_sp, bucket, q, pps, p_dim, s_dim, p_geom)
            h, out_st = self._layer_exec.call_executable(gk, (h, self._group_state_rs(grp, self._stacked), grp_w, (m_dev, p_dev, p_sl_g, p_sc_g)))
            self._put_group_state_rs(grp, out_st, self._stacked)
        fk, _ = self._get_final_fn(bucket, q, capture_aux)
        sample, aux = self._layer_exec.call_executable(fk, (h, self._m_flat_stable), aot_head=(h,), aot_stable=self._m_flat_stable, aot_tail=())
        self._compiled.setdefault((int(bucket), int(q), int(pps), bool(capture_aux)), time.perf_counter() - t0)
        return (sample, aux) if capture_aux else sample

    def prepare_batch(self, batch: SegmentBatch, slots: Sequence[int], *, skip_zero_slots: bool = False, spmd_prefill: Any = None, enumerating: bool = False) -> Tuple[SegmentBatch, List[int]]:
        if self._alloc is None:
            return batch, list(slots)
        out, out_slots = self._alloc.prepare_batch(batch, skip_zero_slots=skip_zero_slots, spmd_prefill=spmd_prefill, enumerating=enumerating, fallback_slots=slots, verify_slots=self._verify_rb.pending_slots())
        if self._alloc.released_slots:
            self._verify_rb.drop_slots(self._alloc.released_slots)
        return out, out_slots

    def _try_forward_ragged(self, batch: SegmentBatch, q_all: Sequence[int], slots: Sequence[int], *, capture_aux: bool, enumerating: bool, future_token_map: Any = None) -> Optional[Any]:
        groups: Dict[int, List[int]] = {}
        eff_bks, planned = self._effective_buckets(), []
        for s, qv in enumerate(q_all):
            groups.setdefault(int(qv), []).append(s)
        for qv, idxs in groups.items():
            slens, sub_sl, slices = tuple(int(batch.seq_lens[s]) for s in idxs), [int(slots[s]) for s in idxs], [(int(batch.cu_q[s]), int(batch.cu_q[s + 1])) for s in idxs]
            sub = SegmentBatch(
                tuple(int(t) for lo, hi in slices for t in batch.token_ids[lo:hi]), tuple(int(p) for lo, hi in slices for p in batch.positions[lo:hi]),
                slens, (qv,) * len(idxs), tuple(qv * i for i in range(len(idxs) + 1)), tuple(batch.block_tables[s] for s in idxs), batch.mode, **slice_batch_mm_fields(batch, slices),
            )
            if (str(sub.mode) == "prefill" and min(slens) == 0) or _rs_form_ok(self._cfg, sub, [qv] * len(idxs), n=self._n, slots=sub_sl, kv_num_blocks=self._kv_num_blocks, buckets=eff_bks, page_tokens=self._page_tokens, pps_grain=_pps_g(max(p + qv for p in slens), self._page_tokens), direct_pages=True) is None:
                return None
            planned.append((qv, idxs, sub, [qv] * len(idxs), sub_sl))
        self._verify_rb.before_step(self, batch, slots, enumerating=enumerating)
        r_ch: List[Any] = [None] * len(q_all)
        a_ch: List[Any] = [None] * len(q_all)
        for qv, idxs, sub, ql, ssl in planned:
            if (so := self.try_forward(sub, ql, ssl, capture_aux=capture_aux, raw_batch=sub, enumerating=False, _skip_rb=True, future_token_map=future_token_map)) is None:
                return None
            ss, sa = so if capture_aux else (so, None)
            for k, s in enumerate(idxs):
                r_ch[s] = ss[k * qv : (k + 1) * qv]
                if capture_aux:
                    a_ch[s] = sa[k * qv : (k + 1) * qv]
        return (self._xp.concatenate(r_ch, axis=0), self._xp.concatenate(a_ch, axis=0)) if capture_aux else self._xp.concatenate(r_ch, axis=0)

    def try_forward(
        self, batch: SegmentBatch, q_all: Sequence[int], slots: Sequence[int], *, capture_aux: bool = False,
        raw_batch: Any = None, enumerating: bool = False, _skip_rb: bool = False, future_token_map: Any = None,
    ) -> Optional[Any]:
        np, alloc = _np(), self._alloc
        if alloc is not None and alloc._step_bypass:
            self.disengage()
            return None
        direct_pages = alloc is None
        if not _skip_rb and direct_pages and len(batch.seq_lens) > 1 and len({int(q) for q in q_all}) > 1 and all(int(q) >= 1 for q in q_all):
            return self._try_forward_ragged(batch, q_all, slots, capture_aux=capture_aux, enumerating=enumerating, future_token_map=future_token_map)
        if not _skip_rb:
            self._verify_rb.before_step(self, batch, slots, enumerating=enumerating)
        pps_g, eff_bks = _pps_g(max((int(p) + int(q) for p, q in zip(batch.seq_lens, q_all)), default=1), self._page_tokens), self._effective_buckets()
        geom = _rs_form_ok(
            self._cfg, batch, q_all, n=self._n, slots=slots, kv_num_blocks=self._kv_num_blocks, buckets=eff_bks,
            page_tokens=self._page_tokens, layout=self._layout, pps_grain=pps_g, live_map=(self._live_map if alloc is not None else None),
            fresh_slots=(None if alloc is None else alloc.fresh_slots), released_slots=(None if alloc is None else alloc.released_slots), direct_pages=direct_pages,
        )
        if geom is None:
            self.disengage()
            rb = raw_batch if raw_batch is not None else batch
            if alloc is not None:
                alloc.request_rebuild()
                if rb.seq_lens and min(int(p) for p in rb.seq_lens) > 0:
                    batch = alloc.rebuild_and_translate(rb, slots, enumerating=enumerating)
                    geom = _rs_form_ok(self._cfg, batch, q_all, n=self._n, slots=slots, kv_num_blocks=self._kv_num_blocks, buckets=eff_bks, page_tokens=self._page_tokens, pps_grain=pps_g, live_map=self._live_map, fresh_slots=alloc.fresh_slots, released_slots=alloc.released_slots)
            elif rb.seq_lens and (str(rb.mode) != "prefill" or min(int(p) for p in rb.seq_lens) > 0):
                batch = rb
                geom = _rs_form_ok(self._cfg, rb, q_all, n=self._n, slots=slots, kv_num_blocks=self._kv_num_blocks, buckets=eff_bks, page_tokens=self._page_tokens, pps_grain=pps_g, direct_pages=True)
            if geom is None:
                if alloc is not None:
                    alloc.clear_step_pre_verify()
                return None
        bucket, q, pps, layout = geom
        if self._stacked is None:
            self._engage(layout)
        if alloc is not None and alloc.fresh_slots and (binds := [layout.slot_map[g] for g in sorted(alloc.fresh_slots) if g in layout.slot_map]):
            ri = spmd_mesh.put_host_array_to_global_sharding(self._jax, np.asarray([r for r, _ in binds], np.int32), (len(binds),), self._repl)
            ji = spmd_mesh.put_host_array_to_global_sharding(self._jax, np.asarray([j for _, j in binds], np.int32), (len(binds),), self._repl)
            if self._stacked is not None:
                self._stacked = {k: (a if k[0] in _PAGE_KINDS else a.at[ri, ji].set(0)) for k, a in self._stacked.items()}
        meta_s = _pack_rs_meta(layout, q, pps, batch, slots, self._pad_page, store=self._store, compress_ratio=int(self._cfg.indexer_compress_ratio), advance_store=False)
        mm_emb_s, mm_mask_s = _pack_rs_mm(batch, slots, layout, bucket, q, int(self._cfg.hidden_size))
        self.ensure_weights_placed()
        ple_np = _pack_ple(self._cfg, self._layers, self._ple_prefix, batch, slots, bucket, q, self._n, on_device=self._ple_on_device)
        if enumerating and q > 1:
            self._verify_rb.snapshot(self, batch, slots, layout, bucket, q, pps)
            if alloc is not None:
                alloc.record_verify_slots(slots, q, batch=(raw_batch if raw_batch is not None else (None if alloc._step_pre_verify else batch)))
        if alloc is not None:
            alloc.clear_step_pre_verify()
        for s_i in range(len(batch.seq_lens)):
            rp_s, _ = self._store.resolve_seq_rope_positions(batch, s_i, int(slots[s_i]))
            self._store.advance_seq_rope_state(batch, s_i, int(slots[s_i]), rp_s, compress_ratio=int(self._cfg.indexer_compress_ratio))
        rw_kw: Dict[str, Any] = {"capture_aux": capture_aux}
        if future_token_map is not None:
            rw_kw["future_token_map"] = future_token_map
        if mm_emb_s is not None and mm_mask_s is not None:
            rw_kw["mm_embeds_stack"], rw_kw["mm_mask_stack"] = mm_emb_s, mm_mask_s
        res = self._run_whole(bucket, q, pps, meta_s, ple_np, **rw_kw)
        sample, aux = res if capture_aux else (res, None)
        self._steps += 1
        n_rows = len(batch.seq_lens) * q
        if capture_aux:
            return (sample[:n_rows], aux[:n_rows]) if n_rows != int(sample.shape[0]) else (sample, aux)
        return sample if n_rows == int(sample.shape[0]) else sample[:n_rows]

    def adopt_to_store(self) -> None:
        if self._stacked is None or self._layout is None:
            return
        srows = self._slot_rows if self._alloc is None else _slot_rows_of(self._live_map, self._layout.n, self._layout.local_slots)
        assert srows is not None
        for (knd, lyr), st in self._stacked.items():
            _unstack_pool_to_table(self._store._by_kind[knd], lyr, knd, st, self._layout, srows, put=self._put, device=self._weights.device_of(lyr), jax_mod=self._jax)

    def disengage(self) -> None:
        if self._stacked is not None:
            self.adopt_to_store()
            self._stacked = self._layout = None
            self._live_map.clear()
            self._disengages += 1

    def warmup(self, buckets: Optional[Sequence[int]] = None, *, q_ladder: Sequence[int] = (1,), capture_aux_modes: Sequence[bool] = (False,), workers: int = 1) -> List[Tuple[int, int, int, bool]]:
        np = _np()
        self.ensure_weights_placed()
        assert self._scan_pack is not None
        pp, valid_b = max(1, min(2, self._kv_num_blocks)), [int(b) for b in (self._buckets if buckets is None else buckets) if int(b) % self._n == 0]
        warmed, rentries, pools_b, stage_jobs, seen_stage = [], [], {}, [], set()
        meta_by_sig = {grp.sig: meta for grp, meta in zip(self._layer_groups, self._group_meta)}
        put_b = lambda a: spmd_mesh.put_host_array_to_global_sharding(self._jax, a, np.shape(a), self._shard_b)
        for b in valid_b:
            b_loc = b // self._n
            lay = _RsLayout(self._n, b, 0, min(max(1, b_loc), max(1, (self._kv_num_blocks - 1) // self._n)), self._kv_num_blocks, {0: (0, 0)})
            pm = pools_b[b] = _build_stacked_pools(lambda k, l: self._store._by_kind[k][l], self._order, lay, _slot_rows_of({}, self._n, b_loc + 1), xp=self._xp, shard_put=put_b, native=self._native_pool, jax_mod=self._jax)
            p_dim = int(pm[("qsa_k", int(self._cfg.full_attn_layers[0]))].shape[1]) if self._cfg.full_attn_layers else 0
            s_dim = int(pm[next(k for k in self._order if k[0] not in _PAGE_KINDS)].shape[1]) if any(k[0] not in _PAGE_KINDS for k in self._order) else 0
            for qq in (int(q) for q in q_ladder):
                eb = SegmentBatch((0,) * qq, tuple(range(qq)), (0,), (qq,), (0, qq), ((),), "decode")
                ms = _pack_rs_meta(lay, qq, pp, eb, [0], self._pad_page)
                ms[:, :] = 0
                o_pi = _meta_layout(b_loc, qq, pp)[3]
                ms[:, o_pi : o_pi + b_loc * pp] = lay.local_scratch
                ps = _pack_ple(self._cfg, self._layers, self._ple_prefix, eb, [0], b, qq, self._n, on_device=self._ple_on_device)
                md, pd, h_s = put_b(ms), put_b(ps), put_b(np.zeros((b * qq, int(self._cfg.hc_dim)), np.float32))
                if int(workers) > 1:
                    self._layer_exec.precompile_unique_groups(
                        "decode", self._layer_groups, (int(b), int(qq), int(pp), int(p_dim), int(s_dim)),
                        build_group_fn=lambda g, _b=b, _q=qq: self._build_group_raw(g.sig, meta_by_sig[g.sig][1], _b, _q, pp, meta_by_sig[g.sig][2]),
                        sample_args_fn=lambda g, _pm=pm, _h=h_s, _md=md, _pd=pd: (_h, self._group_state_rs(g, _pm), meta_by_sig[g.sig][0], (_md, _pd, meta_by_sig[g.sig][3], meta_by_sig[g.sig][4])),
                        donate_argnums=(1,), workers=int(workers),
                    )
                    ek, efn = self._get_embed_fn(b, qq, pp)
                    if self._aot is None and ek not in seen_stage:
                        seen_stage.add(ek)
                        stage_jobs.append((ek, efn, (md, self._emb_stable)))
                for cap in (bool(c) for c in capture_aux_modes):
                    if int(workers) > 1 and self._aot is None:
                        fk, ffn = self._get_final_fn(b, qq, cap)
                        if fk not in seen_stage:
                            seen_stage.add(fk)
                            stage_jobs.append((fk, ffn, (h_s, self._m_flat_stable)))
                    rentries.append((b, qq, pp, cap, ms, ps))
                    warmed.append((b, qq, pp, cap))
        if int(workers) > 1 and stage_jobs:
            if (kept := aot_compile.precompile_bucket_ladder(stage_jobs, workers=min(int(workers), len(stage_jobs)), label="qwen38_decode:stages")) is not None:
                for (k, _fn, _args), (_lo, comp) in zip(stage_jobs, kept):
                    self._layer_exec._compiled[k] = comp
        saved_st, saved_lay = self._stacked, self._layout
        try:
            for b in valid_b:
                self._stacked = pools_b.pop(b)
                for rb, qq, pp, cap, ms, ps in rentries:
                    if rb == b:
                        for _ in range(2 if self._aot is not None else 1):
                            self._run_whole(b, qq, pp, ms, ps, capture_aux=cap)
        finally:
            self._stacked, self._layout = saved_st, saved_lay
        self._warmed_keys = list(warmed)
        return warmed

    def whole_stats(self) -> Dict[str, Any]:
        return {
            "whole_step": True, "ple_on_device": self._ple_on_device, "aot_dispatch": self._aot_on, "enable_cuda_graph": self._cuda_graph_on,
            "compiled_keys": sorted(self._compiled), "warmed_keys": list(self._warmed_keys),
            "aot": self._aot.stats() if self._aot is not None else None, "layer_compile": self._layer_exec.stats(),
        }

    def state(self) -> Dict[str, Any]:
        return {
            "steps": self._steps, "n": self._n, "layout": self._layout.as_dict() if self._layout else None,
            "geometries": [{"bucket": k[0], "q": k[1], "pps": k[2], "first_step_s": round(v, 1)} for k, v in sorted(self._compiled.items())],
            "backend": "jax", "native_pool": self._native_pool, "disengages": self._disengages,
            "alloc": self._alloc.state() if self._alloc is not None else None, "whole_step": self.whole_stats(),
            "ep": {"requested": self._ep_req, "active": self._ep_active, "reason": self._ep_reason, "e_total": self._e_total, "e_local": self._e_l, "ep_weight_layers_placed": []},
        }


__all__ = ["Qwen38RegimeSDecode", "RsVerifyRollback"]
