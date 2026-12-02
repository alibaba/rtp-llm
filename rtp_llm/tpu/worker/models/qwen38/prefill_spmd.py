# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next SPMD Prefill executor (CP+EP / TP+EP per-layer compiled, zero-copy KV)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, multimodal, norms, ple as ple_mod, rope as rope_mod
from rtp_llm.tpu.worker.modules.hybrid import hyper_conn
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, spec_bind as sbind

from .batch_types import (
    SegmentBatch,
    _f8_pair_1l,
    _mrope_cos_sin,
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
from .qsa_ops import _build_cp_meta, _qsa_cp_forward, _qsa_tp_forward
from .weights_pools import _slice_per_layer_scan_weights, build_spmd_scan_weights, share_scan_cache_for_prefill


def _validate_topology(cfg: Qwen38FlashNextConfig, cp_sz: int, tp_sz: int, ep_sz: int) -> None:
    if cp_sz > 1 and tp_sz > 1 and ep_sz > 1:
        raise SpmdPrefillError(f"unsupported 3D cp_tp_ep prefill (cp={cp_sz}, tp={tp_sz}, ep={ep_sz})")
    if cp_sz > 1 and int(cfg.linear_num_value_heads) % cp_sz != 0:
        raise SpmdPrefillError(f"CP+EP requires linear_num_value_heads % cp={cp_sz} == 0")
    if tp_sz > 1 and (int(cfg.num_attention_heads) % tp_sz != 0 or int(cfg.linear_num_value_heads) % tp_sz != 0):
        raise SpmdPrefillError(f"TP requires heads divisible by tp={tp_sz}")
    if ep_sz > 1 and int(cfg.num_experts) % ep_sz != 0:
        raise SpmdPrefillError(f"EP requires num_experts % ep={ep_sz} == 0")


def _conv1d_halo_cp_silu(
    lax: Any, jnp: Any, x_raw: Any, w_conv: Any, valid: Any, starts: Any, seq_ids: Any, *,
    cp_axis: str, cp_size: int, rank: Any, init_conv: Any = None,
) -> Tuple[Any, Any]:
    tl, cd, ker = int(x_raw.shape[0]), int(x_raw.shape[1]), int(w_conv.shape[-1])
    sl, w2, dt, cs = max(0, ker - 1), jnp.asarray(w_conv, jnp.float32).reshape(cd, ker), x_raw.dtype, seq_ids.astype(jnp.int32)
    if sl == 0:
        acc = jnp.where(valid[:, None], jnp.asarray(x_raw, jnp.float32) * w2[:, 0][None, :], jnp.float32(0.0))
        return (acc * norms.sigmoid(acc, jnp=jnp)).astype(dt), jnp.zeros((cd, 0), jnp.float32)
    z_x, z_v = jnp.zeros((sl, cd), dt), jnp.zeros((sl,), jnp.bool_)
    if cp_size > 1:
        if tl >= sl:
            perm = [(i, i + 1) for i in range(cp_size - 1)]
            hx = lax.ppermute(x_raw[-sl:], cp_axis, perm)
            hv = lax.ppermute(valid[-sl:], cp_axis, perm) & (rank > 0)
            hs = lax.ppermute(cs[-sl:], cp_axis, perm)
            if init_conv is not None:
                c0 = (rank == jnp.int32(0)) & (~starts[0])
                hx = jnp.where(c0, jnp.asarray(init_conv, dt).T, hx)
                hv = jnp.where(c0, jnp.ones((sl,), jnp.bool_), hv)
                hs = jnp.where(c0, cs[0], hs)
        else:
            xa = lax.all_gather(x_raw, cp_axis, axis=0, tiled=True)
            vsa = lax.all_gather(jnp.stack([valid.astype(jnp.int32), cs], -1), cp_axis, axis=0, tiled=True)
            if init_conv is not None:
                hx_p = jnp.where(~starts[0], jnp.asarray(init_conv, dt).T, z_x)
                hv_p = jnp.where(~starts[0], jnp.ones((sl,), jnp.bool_), z_v)
                hs_p = jnp.where(~starts[0], jnp.full((sl,), cs[0], jnp.int32), jnp.zeros((sl,), jnp.int32))
            else:
                hx_p, hv_p, hs_p = z_x, z_v, jnp.zeros((sl,), jnp.int32)
            o0 = rank * jnp.int32(tl)
            hx = lax.dynamic_slice(jnp.concatenate([hx_p, xa], 0), (o0, 0), (sl, cd))
            hv = lax.dynamic_slice(jnp.concatenate([hv_p, vsa[:, 0] != 0], 0), (o0,), (sl,))
            hs = lax.dynamic_slice(jnp.concatenate([hs_p, vsa[:, 1]], 0), (o0,), (sl,))
        hs = jnp.where(starts[0], jnp.int32(-1), hs)
    elif init_conv is not None:
        hx = jnp.where(~starts[0], jnp.asarray(init_conv, dt).T, z_x)
        hv = jnp.where(~starts[0], jnp.ones((sl,), jnp.bool_), z_v)
        hs = jnp.where(~starts[0], jnp.full((sl,), cs[0], jnp.int32), jnp.full((sl,), jnp.int32(-1), jnp.int32))
    else:
        hx, hv, hs = z_x, z_v, jnp.full((sl,), jnp.int32(-1), jnp.int32)
    fx, fv, fs = jnp.concatenate([hx, x_raw], 0), jnp.concatenate([hv, valid], 0), jnp.concatenate([hs, cs], 0)
    acc = jnp.zeros((tl, cd), jnp.float32)
    for j in range(ker):
        s_ = slice(j, j + tl)
        acc = acc + jnp.where((fv[s_] & (fs[s_] == cs) & valid)[:, None], fx[s_].astype(jnp.float32), jnp.float32(0.0)) * w2[:, j][None, :]
    y = jnp.where(valid[:, None], acc * norms.sigmoid(acc, jnp=jnp), jnp.float32(0.0))
    li = jnp.where(valid, jnp.arange(tl, dtype=jnp.int32), jnp.int32(-1)).max()
    ha = li >= 0
    ri = jnp.where(ha, li + jnp.int32(1), jnp.int32(0)) + jnp.arange(sl, dtype=jnp.int32)
    ls = fs[jnp.where(ha, li + jnp.int32(sl), jnp.int32(0))]
    conv_st = jnp.where(ha, jnp.where((ha & fv[ri] & (fs[ri] == ls))[:, None], fx[ri].astype(jnp.float32), jnp.float32(0.0)), jnp.zeros((sl, cd), jnp.float32)).T
    return y.astype(dt), conv_st


def _gdn_spmd_forward(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: Any, mixed: Any, valid: Any, starts: Any, *,
    cp_sz: int, tp_sz: int, rank: Any, fp8_qz: Any = None, fp8_o: Any = None,
    gather_st: bool = True, seq_ids: Any = None, init_conv: Any = None, init_rec: Any = None,
) -> Tuple[Any, Any, Any]:
    nk, nv = int(cfg.linear_num_key_heads), int(cfg.linear_num_value_heads)
    dk, dv, ker = int(cfg.linear_key_head_dim), int(cfg.linear_value_head_dim), int(cfg.linear_conv_kernel_dim)
    rep, kd, vd = nv // nk, nk * dk, nv * dv
    is_tpu, tl = (str(jax.default_backend()) == "tpu"), int(mixed.shape[0])
    dt = jnp.bfloat16 if w.out_proj.dtype != jnp.float32 else jnp.float32
    hf, wq, iqz, iba = jnp.asarray(mixed, dt), 2 * kd + vd, w.in_proj_qkvz, w.in_proj_ba
    if fp8_qz is not None and is_tpu:
        fz = lin_mod.fp8_dense_dot(hf, iqz if iqz is not None else w.in_proj_qkv, fp8_qz, lax=lax, jnp=jnp)
        qkv, zr = fz[:, :wq], fz[:, wq:]
    elif iqz is not None:
        qkv, zr = lin_mod.merged_linear_bf16(hf, iqz, (wq, vd), lax=lax, jnp=jnp)
    else:
        qkv, zr = lin_mod.bf16_dot(hf, w.in_proj_qkv, lax=lax, jnp=jnp), lin_mod.bf16_dot(hf, w.in_proj_z, lax=lax, jnp=jnp)
    br, ar = (
        lin_mod.merged_linear_bf16(hf, iba, (nv, nv), lax=lax, jnp=jnp) if iba is not None
        else (lin_mod.bf16_dot(hf, w.in_proj_b, lax=lax, jnp=jnp), lin_mod.bf16_dot(hf, w.in_proj_a, lax=lax, jnp=jnp))
    )
    cw, nw = jnp.asarray(w.conv1d, jnp.float32).reshape(wq, ker), jnp.asarray(w.norm, jnp.float32)
    al, dtb = jnp.asarray(w.A_log, jnp.float32), jnp.asarray(w.dt_bias, jnp.float32)
    if cp_sz > 1:
        se = jnp.cumsum((starts & valid).astype(jnp.int32)) if seq_ids is None else seq_ids
        qc, gc = _conv1d_halo_cp_silu(lax, jnp, qkv.astype(dt) if is_tpu else qkv, cw, valid, starts, se, cp_axis="cp", cp_size=cp_sz, rank=rank, init_conv=init_conv)
        core, rec = gdn_kda.cp_gdn_forward(
            jnp, lax, qc[:, :kd].reshape(tl, nk, dk), qc[:, kd : 2 * kd].reshape(tl, nk, dk), qc[:, 2 * kd :].reshape(tl, nv, dv),
            ar, br, al, dtb, valid, starts, se, dk=dk, dv=dv, cp_axis="cp", cp_size=cp_sz, init_rec=init_rec,
        )
        gn = norms.gated_rms_norm(core, zr.reshape(tl, nv, dv), nw, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
        return lin_mod.fp8_dense_dot(gn.astype(dt).reshape(tl, vd), w.out_proj, fp8_o, lax=lax, jnp=jnp), gc, rec
    skq, ds = ((nk >= tp_sz) and (nk % tp_sz == 0)), lax.dynamic_slice
    nvl, nkl = nv // tp_sz, (nk // tp_sz) if skq else (nv // tp_sz)
    qs, ks, cwq, cwk = qkv[:, :kd].reshape(tl, nk, dk), qkv[:, kd : 2 * kd].reshape(tl, nk, dk), cw[:kd].reshape(nk, dk, ker), cw[kd : 2 * kd].reshape(nk, dk, ker)
    if not skq:
        qs, ks, cwq, cwk = jnp.repeat(qs, rep, 1), jnp.repeat(ks, rep, 1), jnp.repeat(cwq, rep, 0), jnp.repeat(cwk, rep, 0)
    vs, zs, cwv = qkv[:, 2 * kd :].reshape(tl, nv, dv), zr.reshape(tl, nv, dv), cw[2 * kd :].reshape(nv, dv, -1)
    lk, lh, qc_, vc_, sw = rank * jnp.int32(nkl), rank * jnp.int32(nvl), nkl * dk, nvl * dv, max(0, ker - 1)
    qkv_l = jnp.concatenate([ds(qs, (0, lk, 0), (tl, nkl, dk)).reshape(tl, qc_), ds(ks, (0, lk, 0), (tl, nkl, dk)).reshape(tl, qc_), ds(vs, (0, lh, 0), (tl, nvl, dv)).reshape(tl, vc_)], -1)
    cw_l = jnp.concatenate([ds(cwq, (lk, 0, 0), (nkl, dk, ker)).reshape(qc_, ker), ds(cwk, (lk, 0, 0), (nkl, dk, ker)).reshape(qc_, ker), ds(cwv, (lh, 0, 0), (nvl, dv, ker)).reshape(vc_, ker)], 0)
    ah, bh, al_l, dt_l, zh = ds(ar, (0, lh), (tl, nvl)), ds(br, (0, lh), (tl, nvl)), ds(al, (lh,), (nvl,)), ds(dtb, (lh,), (nvl,)), ds(zs, (0, lh, 0), (tl, nvl, dv))
    has_hist = (init_conv is not None) or (init_rec is not None)
    fused = gdn_kda.gdn_v3_prefill_fused(jnp, qkv_l, ah, bh, cw_l, al_l, dt_l, valid, starts, nk=nkl, nv=nvl, dk=dk, dv=dv, ker=ker) if ((not has_hist) and is_tpu and tl <= 128 * 1024) else None
    if fused is not None:
        cl, sc_, rl = fused
    else:
        c_init = None
        if init_conv is not None:
            if int(init_conv.ndim) == 3:
                c_init = jnp.concatenate([init_conv[:nkl].reshape(qc_, sw), init_conv[nkl : 2 * nkl].reshape(qc_, sw), init_conv[2 * nkl :].reshape(vc_, sw)], 0)
            else:
                iq_a, ik_a = init_conv[:kd].reshape(nk, dk, sw), init_conv[kd : 2 * kd].reshape(nk, dk, sw)
                if not skq:
                    iq_a, ik_a = jnp.repeat(iq_a, rep, 0), jnp.repeat(ik_a, rep, 0)
                iv_a = init_conv[2 * kd :].reshape(nv, dv, sw)
                c_init = jnp.concatenate([ds(iq_a, (lk, 0, 0), (nkl, dk, sw)).reshape(qc_, sw), ds(ik_a, (lk, 0, 0), (nkl, dk, sw)).reshape(qc_, sw), ds(iv_a, (lh, 0, 0), (nvl, dv, sw)).reshape(vc_, sw)], 0)
        r_init = None if init_rec is None else (init_rec if int(init_rec.shape[0]) == nvl else ds(init_rec, (lh, 0, 0), (nvl, dk, dv)))
        yc, sc_ = gdn_kda.vectorized_conv1d_silu(jnp, qkv_l.astype(dt) if is_tpu else qkv_l, cw_l, valid, starts, init_st=c_init)
        cl, rl = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, yc[:, :qc_].reshape(tl, nkl, dk), yc[:, qc_ : 2 * qc_].reshape(tl, nkl, dk), yc[:, 2 * qc_ :].reshape(tl, nvl, dv), ah, bh, al_l, dt_l, valid, starts, dk=dk, dv=dv, init_rec=r_init)
    cq, ck, cv = sc_[:qc_].reshape(nkl, dk, sw), sc_[qc_ : 2 * qc_].reshape(nkl, dk, sw), sc_[2 * qc_ :].reshape(nvl, dv, sw)
    nh = norms.gated_rms_norm(cl, zh, nw, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    if tp_sz > 1:
        w_loc = ds(jnp.asarray(w.out_proj, dt).reshape(cfg.hidden_size, nv, dv), (0, lh, 0), (cfg.hidden_size, nvl, dv)).reshape(cfg.hidden_size, vc_)
        ao = spmd_mesh.tp_row_allreduce(lin_mod.bf16_dot(nh.reshape(tl, vc_), w_loc, lax=lax, jnp=jnp), "tp").astype(jnp.float32)
    else:
        ao = lin_mod.fp8_dense_dot(nh.astype(dt).reshape(tl, vd), w.out_proj, fp8_o, lax=lax, jnp=jnp)
    if not gather_st:
        return ao, jnp.concatenate([cq, ck, cv], 0), rl
    if tp_sz > 1:
        cq, ck, cv, rl = (lax.all_gather(x, "tp", axis=0, tiled=True) for x in (cq, ck, cv, rl))
        if not skq:
            cq, ck = cq[::rep], ck[::rep]
    return ao, jnp.concatenate([cq.reshape(kd, -1), ck.reshape(kd, -1), cv.reshape(vd, -1)], 0), rl


def _raw_ple_mode(tbl: Any) -> Optional[str]:
    if type(tbl) is ple_device.PleTableDevice:
        return None if any(s is None for s in tbl.shards) else tbl.ple_dtype
    if type(tbl) is ple_device.PleTableMmap:
        return tbl.ple_dtype
    return None


def _prepare_ple_host(ex: Any, batch: Any, t_pad: int, slots: Sequence[int]) -> Any:
    np = _np()
    jax, jnp, plyrs, tr = ex._jax, ex._jnp, sorted(int(l) for l in ex.cfg.ple_layers), len(batch.token_ids)
    _pfx = lambda sl, fresh=True: None if fresh else (np.asarray(h, dtype=np.int64) if (h := ex._history.get(int(sl))) else None)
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
                ph = pa.astype(np.dtype(jnp.bfloat16)) if (type(w0) is dict and jnp.asarray(w0["key_proj"]).dtype != jnp.float32) else pa
            except TypeError:
                ph = pa
    else:
        ph = np.zeros((1,), np.float32)
    if ex._cp_sz > 1 and plyrs:
        sh = ph.reshape(len(plyrs), ex._cp_sz, t_pad // ex._cp_sz, -1)
        arr = sh.reshape(ex._cp_sz, 1, t_pad // ex._cp_sz, -1) if len(plyrs) == 1 else np.ascontiguousarray(sh.transpose(1, 0, 2, 3))
        return spmd_mesh.put_host_array_to_global_sharding(jax, arr, arr.shape, ex._sharding_cp)
    arr_np = np.ascontiguousarray(ph)
    return spmd_mesh.put_host_array_to_global_sharding(jax, arr_np, arr_np.shape, ex._sharding_repl)


def _ensure_repl_on_mesh(arr: Any, mesh: Any, repl_sh: Any, jax: Any) -> Any:
    cur = pd_wire.arr_sharding(arr)
    if cur is not None and pd_wire.sharding_mesh(cur) == mesh and tuple(cur.spec) == ():
        return arr
    if spmd_mesh.is_fully_addressable(arr) and spmd_mesh.is_fully_addressable(repl_sh):
        return jax.device_put(arr, repl_sh)
    return spmd_mesh.put_host_array_to_global_sharding(jax, spmd_mesh.to_host_np(jax, arr), tuple(arr.shape), repl_sh, dtype=arr.dtype)


class Qwen38SpmdPrefill:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, weights: Any, store: Any, spmd_cfg: Any, *,
        devices: Optional[Sequence[Any]] = None, gmm_fn: Any = None, aot_dispatcher: Any = None,
        history: Optional[Dict[int, List[int]]] = None, dense_fp8_weights: Optional[bool] = None,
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

        self._P, self._sharding_cp, self._sharding_repl = P, NamedSharding(self._mesh, P("cp", None)), NamedSharding(self._mesh, P())
        self._aot = aot_dispatcher if aot_dispatcher is not None else (aot_compile.AotDispatcher() if (spmd_cfg.aot_dispatch or spmd_cfg.enable_cuda_graph) else None)
        self._compiled_keys: Set[Tuple[int, bool]] = set()
        self._stack_jits: Dict[Any, Any] = {}
        self._steps, self._runner_pools, self._own_history = 0, None, (history is None)
        self._history: Dict[int, List[int]] = history if history is not None else {}
        self._dense_fp8_weights = dense_fp8_weights
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(
            jax=jax, aot_dispatcher=self._aot, extra_compiler_options=_qwen38_tpu_step_opts(jax, jnp), label="qwen38_prefill",
        )
        self._page_tokens = int(store.qsa_k[int(cfg.full_attn_layers[0])].shape[1]) if cfg.full_attn_layers else 128
        emb_raw = weights.embed()
        self._embed_bf16 = spmd_mesh.put_host_array_to_global_sharding(jax, emb_raw, tuple(emb_raw.shape), self._sharding_repl)
        self._mixer, self._layers = weights.mixer(), [weights.layer(i) for i in range(cfg.num_hidden_layers)]
        sc = self._scan_pack = self._place_weights()
        self._layer_w, self._layer_w_specs = _slice_per_layer_scan_weights(sc, P)
        self._layer_sigs = tuple((bool(x), bool(y)) for x, y in zip(sc["is_gdn"], sc["has_ple"]))
        self._layer_groups = layer_compile.plan_layer_groups(self._layer_sigs)
        self._g_slots, self._q_slots, self._p_slots = (tuple(int(x) for x in sc[k]) for k in ("g_slots", "q_slots", "p_slots"))
        self._ple_scales = tuple(_ple_scale_of(self._layers[int(l)].ple_lookup) for l in sorted(int(l) for l in cfg.ple_layers))
        np, put_r = _np(), lambda a: spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, self._sharding_repl)
        self._grp_slot_meta = tuple(
            (
                put_r(np.asarray([max(0, self._p_slots[i]) for i in g.layer_indices], np.int32)),
                put_r(np.asarray([self._ple_scales[self._p_slots[i]] if (0 <= self._p_slots[i] < len(self._ple_scales)) else 1.0 for i in g.layer_indices], np.float32)),
                put_r(np.asarray([max(0, self._g_slots[i]) for i in g.layer_indices], np.int32)),
                put_r(np.asarray([max(0, self._q_slots[i]) for i in g.layer_indices], np.int32)),
            )
            for g in self._layer_groups
        )

    def _place_weights(self) -> Dict[str, Any]:
        cached = self.weights._spmd_scan_cache
        if type(cached) is dict and (reused := share_scan_cache_for_prefill(cached, self._mesh, self._P, self._cp_sz, self._tp_sz, self._ep_sz, self._jax)) is not None:
            if reused.get("embed_bf16") is not None:
                self._embed_bf16 = reused["embed_bf16"]
            else:
                reused["embed_bf16"] = self._embed_bf16
            return reused
        if self._layers and ((b0 := self._layers[0].bound) is None or int(b0.w13_q.size) == 0 or int(b0.w2_q.size) == 0):
            raise SpmdPrefillError("unstacked MoE buffers released and cached scan pack topology mismatch")
        dense_fp8 = bool(self._dense_fp8_weights) if self._dense_fp8_weights is not None else bool(self.weights.dw.plan.dense_fp8)
        sc = build_spmd_scan_weights(
            self.cfg, self._layers, self._mixer, jax=self._jax, lax=self._lax, jnp=self._jnp, mesh=self._mesh,
            cp_sz=self._cp_sz, tp_sz=self._tp_sz, ep_sz=self._ep_sz, P=self._P, ep_axes=("cp", "tp"), dense_fp8_weights=dense_fp8,
        )
        sc["embed_bf16"] = self._embed_bf16
        self.weights._spmd_scan_cache = sc
        return sc

    def join_pending_commit(self) -> None:
        return None

    def close(self) -> None:
        return None

    def _get_embed_fn(self, t_pad: int, *, has_mm: bool = False) -> Tuple[Tuple[Any, ...], Any]:
        key = ("prefill", "embed", int(t_pad), True) if has_mm else ("prefill", "embed", int(t_pad))

        def _build() -> Any:
            jax, jnp, lax, cfg, P, cp_sz = self._jax, self._jnp, self._lax, self.cfg, self._P, self._cp_sz
            sh_1, sh_t = (P("cp") if cp_sz > 1 else P()), (P("cp", None) if cp_sz > 1 else P())
            cpm_sp = (P(), P(), P(), P(), P(), P("cp", None), P("cp", None), P(), P(), P(), P(), P(), P(), P(), P("cp")) if cp_sz > 1 else ()

            def _core(ids: Any, pos: Any, rp_t3: Any, sids: Any, val: Any, sts: Any, mm_e: Any, mm_m: Any, emb: Any) -> Tuple[Any, Any]:
                ids, pos, sids, val, sts = (x.reshape(-1) for x in (ids, pos, sids, val, sts))
                x = emb[jnp.clip(ids, 0, max(1, int(emb.shape[0])) - 1)]
                if has_mm and mm_e is not None and mm_m is not None:
                    x = jnp.where(mm_m.reshape(-1)[:, None], mm_e.reshape(-1, int(cfg.hidden_size)).astype(emb.dtype), x)
                h = jnp.concatenate([x] * cfg.hc_count, -1).astype(jnp.float32)
                if cp_sz <= 1:
                    return h, ()
                cpm = _build_cp_meta(jnp, lax, cfg, pos, sids, val, sts, cp_axis="cp", cp_size=cp_sz, rope_pos_l=rp_t3.reshape(-1, 3).T)
                return h, tuple(cpm[k] for k in ("pos_all", "seq_all", "val_all", "st_all", "rope_pos_all", "cos_l", "sin_l", "blk_seq", "blk_complete", "blk_pos0", "blk_pos_end", "cos_b", "sin_b", "last_valid_rank", "k_blk_ok_l"))

            if has_mm:
                _body, in_sp = (lambda ids, pos, rp, sids, val, sts, me, mm, emb: _core(ids, pos, rp, sids, val, sts, me, mm, emb)), (sh_1, sh_1, sh_t, sh_1, sh_1, sh_1, sh_t, sh_1, P())
            else:
                _body, in_sp = (lambda ids, pos, rp, sids, val, sts, emb: _core(ids, pos, rp, sids, val, sts, None, None, emb)), (sh_1, sh_1, sh_t, sh_1, sh_1, sh_1, P())
            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=in_sp, out_specs=(sh_t, cpm_sp))

        return key, self._layer_exec.get_or_build(key, _build)

    def _get_group_fn(
        self, sig: Tuple[Tuple[bool, bool], ...], grp_w_specs: Tuple[Any, ...], t_pad: int, *, nb_pad: int, hist_t_pad: int = 0,
    ) -> Tuple[Tuple[Any, ...], Any]:
        has_hist = int(hist_t_pad) > 0
        key = ("prefill", sig, int(t_pad), int(nb_pad), int(hist_t_pad)) if has_hist else ("prefill", sig, int(t_pad))

        def _build() -> Any:
            jax, jnp, lax, cfg, P, sc = self._jax, self._jnp, self._lax, self.cfg, self._P, self._scan_pack
            cp_sz, tp_sz, ep_sz, gmm_fn = self._cp_sz, self._tp_sz, self._ep_sz, self._gmm_fn
            ep_ax, c_ep = ("cp" if cp_sz > 1 else "tp"), set(sc["c_ep_set"])
            c_rb, g_rb, q_rb, p_rb, np_ = sc["c_rb"], sc["g_rb"], sc["q_rb"], sc["p_rb"], int(sc["n_ple"])
            nkg, nvg, dkg, dvg = int(cfg.linear_num_key_heads), int(cfg.linear_num_value_heads), int(cfg.linear_key_head_dim), int(cfg.linear_value_head_dim)
            kvhq, dq, c_rat, di = int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_compress_ratio), int(cfg.indexer_head_dim)
            loc_gdn = bool(cp_sz == 1 and tp_sz > 1 and dkg == dvg and nkg >= tp_sz and (nkg % tp_sz) == 0)
            nkl = (nkg // tp_sz) if loc_gdn else nkg
            sh_1, sh_t, psp = (P("cp") if cp_sz > 1 else P()), (P("cp", None) if cp_sz > 1 else P()), (P("cp", None) if (cp_sz > 1 and np_ > 0) else P())
            cpm_sp = (P(), P(), P(), P(), P(), P("cp", None), P("cp", None), P(), P(), P(), P(), P(), P(), P(), P("cp")) if cp_sz > 1 else ()
            st_sp = tuple((((P(),) if ple_on else ()) + ((P(), P()) if gdn_on else (P(), P(), P(), P()))) for gdn_on, ple_on in sig)
            sh_hk = P(None, "cp", None, None) if cp_sz > 1 else P()
            hist_sp = (P(), P(), P(), P(), sh_hk, sh_hk, P(), P(), P()) if has_hist else ()
            meta_sp = (sh_1, sh_t, sh_1, sh_1, sh_1, psp, cpm_sp, P(), P(), P(), P(), P(), P(), P(), P(), hist_sp)
            cpm_keys = ("pos_all", "seq_all", "val_all", "st_all", "rope_pos_all", "cos_l", "sin_l", "blk_seq", "blk_complete", "blk_pos0", "blk_pos_end", "cos_b", "sin_b", "last_valid_rank", "k_blk_ok_l")

            def _body(h: Any, grp_st: Any, grp_w: Any, meta: Any) -> Tuple[Any, Tuple[Any, ...]]:
                pos, rp_t3, seq_ids, valid, seq_start, ple_stack, cpm_t, tok_rows, blk_rows, blk_pos0, c_scal, p_sl_g, p_sc_g, g_sl_g, q_sl_g, hist_p = meta
                pos, seq_ids, valid, seq_start = (x.reshape(-1) for x in (pos, seq_ids, valid, seq_start))
                rp_l, ple_loc = rp_t3.reshape(-1, 3).T, (ple_stack.reshape(ple_stack.shape[1:]) if (cp_sz > 1 and np_ > 0) else ple_stack)
                rk, sl0, nf_s, tl_rem, ptail_s = lax.axis_index("cp" if cp_sz > 1 else "tp"), c_scal[0], c_scal[1], c_scal[2], c_scal[3]
                if has_hist:
                    init_gc, init_gr, init_p, init_ring, hist_k, hist_v, hist_blk, prev_arr, ob0_arr = hist_p
                    prev_i32, ob0_i32 = prev_arr.reshape(()).astype(jnp.int32), ob0_arr.reshape(3).astype(jnp.int32)
                else:
                    init_gc = init_gr = init_p = init_ring = hist_k = hist_v = hist_blk = prev_i32 = ob0_i32 = None
                cpm = None if cp_sz <= 1 else dict(zip(cpm_keys, cpm_t))
                cb_b, sb_b = _mrope_cos_sin(jnp, blk_pos0, cfg, is_3d=True) if nb_pad > 0 else (None, None)
                ar_c, pad_tail = jnp.arange(c_rat, dtype=jnp.int32), max(c_rat, nb_pad * c_rat + c_rat - int(t_pad))
                t_ix = jnp.minimum(nf_s * jnp.int32(c_rat) + ar_c, jnp.int32(nb_pad * c_rat + c_rat - 1))
                out_st = []
                for j, (gdn_on, ple_on) in enumerate(sig):
                    wc, wa, wp, wf8c, wf8a = grp_w[j]
                    st_j, s_off = grp_st[j], 0
                    ahc, mhc, mw, bl = c_rb([wc[k].reshape(wc[k].shape[2:]) if (ep_sz > 1 and k in c_ep) else wc[k] for k in range(len(wc))])
                    ple_out: Tuple[Any, ...] = ()
                    if ple_on and np_ > 0:
                        ple_p, s_off, ps_j = st_j[0], 1, p_sl_g[j]
                        inj, pcf = ple_mod.ple_halo_cp_forward(
                            jnp, lax, cfg, p_rb(wp), h, ple_loc[ps_j], valid, seq_start, cp_axis=("cp" if cp_sz > 1 else None),
                            cp_size=cp_sz, ple_scale=p_sc_g[j], conv_init=(init_p[ps_j] if init_p is not None else None),
                        )
                        h, ple_out = (h + inj).astype(jnp.float32), (ple_p.at[sl0].set(pcf.astype(ple_p.dtype)),)
                    mx, ia = hyper_conn.hc_before_bf16(jnp, lax, h, ahc, cfg.hidden_size, cfg.hc_count)
                    if gdn_on:
                        gc_p, gr_p, gs_j = st_j[s_off], st_j[s_off + 1], g_sl_g[j]
                        ao, gcn, grn = _gdn_spmd_forward(
                            jax, jnp, lax, cfg, g_rb(wa), mx, valid, seq_start, cp_sz=cp_sz, tp_sz=tp_sz, rank=rk,
                            fp8_qz=_f8_pair_1l(wf8a, 0), fp8_o=_f8_pair_1l(wf8a, 1), gather_st=(not (cp_sz > 1 or loc_gdn)),
                            seq_ids=seq_ids, init_conv=(init_gc[gs_j] if init_gc is not None else None), init_rec=(init_gr[gs_j] if init_gr is not None else None),
                        )
                        if cp_sz > 1 and cpm is not None:
                            kg = rk == cpm["last_valid_rank"]
                            gcn, grn = lax.psum(jnp.where(kg, gcn, jnp.float32(0.0)), "cp"), lax.psum(jnp.where(kg, grn, jnp.float32(0.0)), "cp")
                        elif loc_gdn:
                            gc_a, grn = lax.all_gather(gcn, "tp", axis=0, tiled=False), lax.all_gather(grn, "tp", axis=0, tiled=True)
                            gcn = jnp.concatenate([gc_a[:, :nkl].reshape(nkg * dkg, -1), gc_a[:, nkl : 2 * nkl].reshape(nkg * dkg, -1), gc_a[:, 2 * nkl :].reshape(nvg * dvg, -1)], 0)
                        st_upd = ple_out + (gc_p.at[sl0].set(gcn.astype(gc_p.dtype)), gr_p.at[sl0].set(grn.astype(gr_p.dtype)))
                    else:
                        qk_p, qv_p, qi_p, qr_p, qs_j = st_j[s_off], st_j[s_off + 1], st_j[s_off + 2], st_j[s_off + 3], q_sl_g[j]
                        qw = q_rb(wa)
                        h_kw = {
                            "hist_blk": (hist_blk[qs_j] if hist_blk is not None else None),
                            "init_ring": (init_ring[qs_j] if init_ring is not None else None),
                            "prev_i32": prev_i32, "open_blk_pos0": ob0_i32,
                        }
                        if cp_sz > 1:
                            ao, kl, vl, rl = _qsa_cp_forward(
                                jax, jnp, lax, cfg, qw, mx, pos, seq_ids, valid, cp_axis="cp", cp_size=cp_sz,
                                fp8_qi=_f8_pair_1l(wf8a, 0), fp8_o=_f8_pair_1l(wf8a, 1), cp_meta=cpm, rope_pos_l=rp_l,
                                hist_k_loc=(hist_k[qs_j] if hist_k is not None else None), hist_v_loc=(hist_v[qs_j] if hist_v is not None else None), **h_kw,
                            )
                            kvf, tl_l = kvhq * dq, int(kl.shape[0])
                            kvr = lax.all_gather(jnp.concatenate([kl.reshape(tl_l, kvf), vl.reshape(tl_l, kvf), rl], 1), "cp", axis=0, tiled=True)
                            kl, vl, rl = kvr[:, :kvf].reshape(int(t_pad), kvhq, dq), kvr[:, kvf : 2 * kvf].reshape(int(t_pad), kvhq, dq), kvr[:, 2 * kvf :]
                        else:
                            ao, kl, vl, rl = _qsa_tp_forward(
                                jax, jnp, lax, cfg, qw, mx, pos, seq_ids, valid, tp_axis="tp", tp_size=tp_sz, rank=rk,
                                fp8_qi=_f8_pair_1l(wf8a, 0), fp8_o=_f8_pair_1l(wf8a, 1), rope_pos=rp_l,
                                hist_k=(hist_k[qs_j] if hist_k is not None else None), hist_v=(hist_v[qs_j] if hist_v is not None else None), **h_kw,
                            )
                        qk_n = qk_p.reshape(-1, kvhq, dq).at[tok_rows].set(kl.astype(qk_p.dtype), mode="drop").reshape(qk_p.shape)
                        qv_n = qv_p.reshape(-1, kvhq, dq).at[tok_rows].set(vl.astype(qv_p.dtype), mode="drop").reshape(qv_p.shape)
                        shift_r = jnp.int32(c_rat) - ptail_s
                        r_right = jnp.where((ar_c >= shift_r)[:, None], qr_p[sl0].astype(jnp.float32)[(ar_c - shift_r) % c_rat], jnp.float32(0.0))
                        r_aligned = lax.dynamic_slice(jnp.concatenate([r_right, rl.astype(jnp.float32), jnp.zeros((pad_tail, di), jnp.float32)], 0), (shift_r, 0), (nb_pad * c_rat + c_rat, di))
                        if nb_pad > 0:
                            bv = rope_mod.apply_partial_rope(norms.zero_centered_rms_norm(r_aligned[: nb_pad * c_rat].reshape(nb_pad, c_rat, -1).mean(1), qw["indexer"]["k_layernorm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)[:, None, :], cb_b, sb_b, jnp=jnp)[:, 0, :]
                            qi_n = qi_p.reshape(-1, di).at[blk_rows].set(bv.astype(qi_p.dtype), mode="drop").reshape(qi_p.shape)
                        else:
                            qi_n = qi_p
                        qr_n = qr_p.at[sl0].set(jnp.where((ar_c < tl_rem)[:, None], r_aligned[t_ix], jnp.float32(0.0)).astype(qr_p.dtype))
                        st_upd = ple_out + (qk_n, qv_n, qi_n, qr_n)
                    h = hyper_conn.hc_combine_bf16(jnp, h, ao, ia)
                    mxm, im = hyper_conn.hc_before_bf16(jnp, lax, h, mhc, cfg.hidden_size, cfg.hc_count)
                    moe_o = moe_forward_qwen38(
                        jax, jnp, lax, cfg, mw.gate, mw.shared, mw.shared_gate, bl.w13_q, bl.w2_q, bl.w13_scale, bl.w2_scale, mxm,
                        ep_axis=ep_ax, ep_size=ep_sz, sharded_tokens=(cp_sz > 1), gmm_fn=gmm_fn,
                        fp8_sgu=_f8_pair_1l(wf8c, 0), fp8_sdn=_f8_pair_1l(wf8c, 1), quant_mode=bl.quant_mode, phase="prefill",
                    )
                    h = hyper_conn.hc_combine_bf16(jnp, h, moe_o, im)
                    out_st.append(st_upd)
                return h, tuple(out_st)

            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(sh_t, st_sp, grp_w_specs, meta_sp), out_specs=(sh_t, st_sp))

        return key, self._layer_exec.get_or_build(key, _build, donate_argnums=(1,))

    def _get_final_fn(self, t_pad: int, capture_aux: bool) -> Tuple[Tuple[Any, ...], Any]:
        key = ("prefill", "final_norm", int(t_pad), bool(capture_aux))

        def _build() -> Any:
            jax, jnp, lax, cfg, P, cp_sz, m_rb = self._jax, self._jnp, self._lax, self.cfg, self._P, self._cp_sz, self._scan_pack["m_rb"]
            sh_t = P("cp", None) if cp_sz > 1 else P()
            _body = lambda h, mfl: (hc_final_mix(jnp, lax, h, m_rb(mfl), cfg.hc_count, cfg.hidden_size), (h if capture_aux else jnp.zeros((1,), jnp.float32)))
            return spmd_mesh.shard_map_compat(jax, _body, mesh=self._mesh, in_specs=(sh_t, self._scan_pack["m_specs"]), out_specs=(sh_t, sh_t if capture_aux else P()))

        return key, self._layer_exec.get_or_build(key, _build)

    def _get_group_store_state(self, grp: layer_compile.LayerGroupSpec) -> Tuple[Any, ...]:
        st, mesh, rsh, jax = self.store, self._mesh, self._sharding_repl, self._jax
        er = lambda a: _ensure_repl_on_mesh(a, mesh, rsh, jax)
        out = []
        for idx in grp.layer_indices:
            gdn_on, ple_on = self._layer_sigs[idx]
            p_t = (er(st.ple_conv[idx]),) if ple_on else ()
            out.append(p_t + ((er(st.gdn_conv[idx]), er(st.gdn_recurrent[idx])) if gdn_on else (er(st.qsa_k[idx]), er(st.qsa_v[idx]), er(st.indexer[idx]), er(st.ring[idx]))))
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
                st.qsa_k[idx], st.qsa_v[idx], st.indexer[idx], st.ring[idx] = sj[off], sj[off + 1], sj[off + 2], sj[off + 3]

    def _bucket_for(self, t_real: int) -> int:
        if (hit := next((int(b) for b in self.spmd_cfg.prefill_token_buckets if b >= t_real and b % self._cp_sz == 0), None)) is not None:
            return hit
        align = math.lcm(self._cp_sz, 512) if int(t_real) >= 512 else self._cp_sz
        return max(align, -(-int(t_real) // align) * align)

    def _bucket_hist(self, prev: int) -> int:
        if int(prev) <= 0:
            return 0
        pt, c = int(self._page_tokens), int(self.cfg.indexer_compress_ratio)
        need, unit, k = ((int(prev) + pt - 1) // pt) * pt, math.lcm(pt, self._cp_sz * c), 1
        while k * unit < need:
            k *= 2
        return int(k * unit)

    def _build_hist_pack(self, slot: int, pages: Sequence[int], prev: int, hist_t_pad: int, rp_ob0: Any) -> Tuple[Any, ...]:
        np = _np()
        jax, jnp, cfg, store = self._jax, self._jnp, self.cfg, self.store
        pt, c = int(self._page_tokens), int(cfg.indexer_compress_ratio)
        pb, n_pages = pt // c, int(hist_t_pad) // pt
        p_idx = np.zeros((n_pages,), np.int32)
        if (n_copy := min(n_pages, len(pages))) > 0:
            p_idx[:n_copy] = np.asarray(pages[:n_copy], dtype=np.int32)
        snap = store.snapshot_slot(int(slot))
        gc_np = np.stack([snap["gdn_conv"][int(l)] for l in cfg.gdn_layers], 0).astype(np.float32)
        gr_np = np.stack([snap["gdn_recurrent"][int(l)] for l in cfg.gdn_layers], 0).astype(np.float32)
        p_lyrs = sorted(int(l) for l in cfg.ple_layers)
        p_np = np.stack([snap["ple_conv"][l] for l in p_lyrs], 0).astype(np.float32) if p_lyrs else np.zeros((0, cfg.hc_count * cfg.hidden_size, cfg.ple_conv_state_len), np.float32)
        r_np = np.stack([snap["qsa_ring"][int(l)] for l in cfg.full_attn_layers], 0).astype(np.float32)
        sh_repl = self._sharding_repl
        sh_hk = jax.sharding.NamedSharding(self._mesh, self._P(None, "cp", None, None)) if self._cp_sz > 1 else sh_repl
        kvh_q, d_q, d_idx_q = int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim)

        def _gather_layers(tbl: Dict[int, Any], out_shape: Tuple[int, ...], target_sh: Any, out_dt: Any) -> Any:
            rows: List[Tuple[bool, Any]] = []
            t_addr = spmd_mesh.is_fully_addressable(target_sh)
            for lyr in cfg.full_attn_layers:
                arr = tbl[int(lyr)]
                if type(arr) is np.ndarray:
                    rows.append((False, arr[p_idx].astype(np.float32).reshape(out_shape)))
                    continue
                row_dev = arr[spmd_mesh.put_replicated_for_array(jax, arr, p_idx)].astype(out_dt).reshape(out_shape)
                rsh = pd_wire.arr_sharding(row_dev)
                if rsh is not None and rsh.device_set == target_sh.device_set:
                    rows.append((True, row_dev))
                elif spmd_mesh.is_fully_addressable(row_dev) and t_addr:
                    rows.append((True, jax.device_put(row_dev, sh_repl)))
                else:
                    rows.append((False, spmd_mesh.to_host_np(jax, row_dev, dtype=np.float32)))
            if all(is_dev for is_dev, _ in rows):
                dev_rows = [r for _, r in rows]
                skey = (len(dev_rows), tuple(int(d) for d in dev_rows[0].shape), dev_rows[0].dtype, repr(target_sh.spec), id(target_sh.mesh))
                sfn = self._stack_jits.get(skey)
                if sfn is None:
                    sfn = self._stack_jits[skey] = jax.jit(lambda *rs: jnp.stack(rs, axis=0), out_shardings=target_sh)
                return sfn(*dev_rows)
            st_np = np.stack([spmd_mesh.to_host_np(jax, r, dtype=np.float32) if is_dev else r for is_dev, r in rows], 0)
            return spmd_mesh.put_host_array_to_global_sharding(jax, st_np, st_np.shape, target_sh, dtype=out_dt)

        put_r = lambda a: spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, sh_repl)
        return (
            put_r(gc_np), put_r(gr_np), put_r(p_np), put_r(r_np),
            _gather_layers(store.qsa_k, (hist_t_pad, kvh_q, d_q), sh_hk, jnp.bfloat16),
            _gather_layers(store.qsa_v, (hist_t_pad, kvh_q, d_q), sh_hk, jnp.bfloat16),
            _gather_layers(store.indexer, (n_pages * pb, d_idx_q), sh_repl, jnp.float32),
            put_r(np.asarray(prev, np.int32)), put_r(np.asarray(rp_ob0, np.int32).reshape(3)),
        )

    def try_forward(self, batch: Any, q_all: Any, slots: Sequence[int], capture_aux: bool = False) -> Any:
        del q_all
        return None if (str(batch.mode) != "prefill" or not batch.seq_lens) else self.forward(batch, slots, capture_aux=capture_aux)

    def forward(self, batch: Any, slots: Sequence[int], *, capture_aux: bool = False) -> Any:
        np = _np()
        if len(batch.seq_lens) > 1:
            outs = []
            for s in range(len(batch.seq_lens)):
                lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
                outs.append(self.forward(SegmentBatch(batch.token_ids[lo:hi], batch.positions[lo:hi], (batch.seq_lens[s],), (hi - lo,), (0, hi - lo), (batch.block_tables[s],), batch.mode, batch.prefill_chunk_override, **slice_batch_mm_fields(batch, [(lo, hi)])), [slots[s]], capture_aux=capture_aux))
            return (self._jnp.concatenate([o[0] for o in outs], 0), self._jnp.concatenate([o[1] for o in outs], 0)) if capture_aux else self._jnp.concatenate(outs, 0)
        tr, jax, cfg, st = len(batch.token_ids), self._jax, self.cfg, self.store
        t_pad = self._bucket_for(tr)
        ids, pos, sids = np.zeros(t_pad, np.int32), np.zeros(t_pad, np.int32), np.zeros(t_pad, np.int32)
        rp_3t, val, sts = np.zeros((3, t_pad), np.int32), np.zeros(t_pad, bool), np.zeros(t_pad, bool)
        ids[:tr] = np.clip(np.asarray(batch.token_ids, np.int64), 0, max(1, int(cfg.vocab_size)) - 1).astype(np.int32)
        pos[:tr] = np.asarray(batch.positions, np.int32)
        sl0, prev, tabs = int(slots[0]), int(batch.seq_lens[0]), list(batch.block_tables[0])
        rp_s, rp_ob0 = st.resolve_seq_rope_positions(batch, 0, sl0)
        if tr > 0:
            rp_3t[:, :tr] = rp_s
        val[:tr], sts[0] = True, ((tr > 0) and (prev == 0))
        sh1 = jax.sharding.NamedSharding(self._mesh, self._P("cp")) if self._cp_sz > 1 else self._sharding_repl
        sh_t = self._sharding_cp if self._cp_sz > 1 else self._sharding_repl
        ids_d, pos_d, sids_d, val_d, sts_d = (spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, sh1) for a in (ids, pos, sids, val, sts))
        rp_t3 = np.ascontiguousarray(rp_3t.T)
        rp_t3_d, ple_d = spmd_mesh.put_host_array_to_global_sharding(jax, rp_t3, rp_t3.shape, sh_t), _prepare_ple_host(self, batch, t_pad, slots)
        has_mm = bool(batch.mm_features)
        if has_mm:
            mm_emb_np, mm_mask_np = multimodal.scatter_mm_slices_np(
                batch.mm_features, batch.mm_feature_locs, (t_pad,), int(cfg.hidden_size), [(0, tr, (0,))],
            )
            mm_emb_d = spmd_mesh.put_host_array_to_global_sharding(jax, mm_emb_np, mm_emb_np.shape, sh_t)
            mm_mask_d = spmd_mesh.put_host_array_to_global_sharding(jax, mm_mask_np, mm_mask_np.shape, sh1)
        hist_t_pad = self._bucket_hist(prev)
        hist_pack = self._build_hist_pack(sl0, tabs, prev, hist_t_pad, rp_ob0) if hist_t_pad > 0 else ()
        c_rat, pt = int(cfg.indexer_compress_ratio), int(self._page_tokens)
        pb, prev_tail, now = pt // c_rat, (prev % c_rat if c_rat > 0 else 0), prev + tr
        b0, b1 = (prev // c_rat if c_rat > 0 else 0), (now // c_rat if c_rat > 0 else 0)
        nf, tl_rem = b1 - b0, now - b1 * c_rat
        nb_pad = ((t_pad + (c_rat - 1 if hist_t_pad > 0 else 0)) // c_rat) if c_rat > 0 else 0
        l0 = int(cfg.full_attn_layers[0]) if cfg.full_attn_layers else -1
        tok_r = np.full((t_pad,), int(st.qsa_k[l0].shape[0]) * pt if l0 >= 0 else 0, np.int32)
        blk_r = np.full((max(1, nb_pad),), int(st.indexer[l0].shape[0]) * pb if l0 >= 0 else 0, np.int32)
        blk_p0 = np.zeros((3, max(1, nb_pad)), np.int32)
        if tr > 0 and tabs:
            tok_r[:tr] = [tabs[p // pt] * pt + (p % pt) for p in range(prev, now)]
        if nf > 0 and nb_pad > 0 and tabs:
            b_idx = np.arange(b0, b1, dtype=np.int32)
            blk_r[:nf] = [tabs[int(b) // pb] * pb + (int(b) % pb) for b in b_idx]
            blk_p0[:, :nf] = np.stack([rp_s[:, int(st_p) - prev] if int(st_p) >= prev else rp_ob0 for st_p in (b_idx * c_rat)], axis=1)
        tok_rd, blk_rd, blk_p0d, scal_d = (
            spmd_mesh.put_host_array_to_global_sharding(jax, a, a.shape, self._sharding_repl)
            for a in (tok_r, blk_r[:nb_pad] if nb_pad > 0 else blk_r[:0], blk_p0[:, :nb_pad] if nb_pad > 0 else blk_p0[:, :0], np.asarray([sl0, nf, tl_rem, prev_tail], np.int32))
        )
        ek, _ = self._get_embed_fn(t_pad, has_mm=has_mm)
        if has_mm:
            h, cpm_t = self._layer_exec.call_executable(ek, (ids_d, pos_d, rp_t3_d, sids_d, val_d, sts_d, mm_emb_d, mm_mask_d, self._embed_bf16))
        else:
            eh = (ids_d, pos_d, rp_t3_d, sids_d, val_d, sts_d)
            h, cpm_t = self._layer_exec.call_executable(ek, eh + (self._embed_bf16,), aot_head=(eh if hist_t_pad == 0 else None), aot_stable=(self._embed_bf16 if hist_t_pad == 0 else None), aot_tail=(() if hist_t_pad == 0 else None))
        for grp, (ps_g, psc_g, gs_g, qs_g) in zip(self._layer_groups, self._grp_slot_meta):
            grp_w, grp_w_sp = tuple(self._layer_w[i] for i in grp.layer_indices), tuple(self._layer_w_specs[i] for i in grp.layer_indices)
            gk, _ = self._get_group_fn(grp.sig, grp_w_sp, t_pad, nb_pad=nb_pad, hist_t_pad=hist_t_pad)
            h, new_st = self._layer_exec.call_executable(gk, (h, self._get_group_store_state(grp), grp_w, (pos_d, rp_t3_d, sids_d, val_d, sts_d, ple_d, cpm_t, tok_rd, blk_rd, blk_p0d, scal_d, ps_g, psc_g, gs_g, qs_g, hist_pack)))
            self._set_group_store_state(grp, new_st)
        fk, _ = self._get_final_fn(t_pad, capture_aux)
        can_aot = (not has_mm) and (hist_t_pad == 0)
        smp, aux = self._layer_exec.call_executable(fk, (h, self._scan_pack["m_flat"]), aot_head=((h,) if can_aot else None), aot_stable=(self._scan_pack["m_flat"] if can_aot else None), aot_tail=(() if can_aot else None))
        st.advance_seq_rope_state(batch, 0, sl0, rp_s, compress_ratio=c_rat)
        if self._own_history:
            keep = int(cfg.ngram_size) - 1
            if prev == 0:
                self._history[sl0] = []
            if keep > 0:
                hist = self._history.setdefault(sl0, [])
                hist.extend(int(t) for t in ple_batch_token_ids(batch, cfg.eos_token_id)[max(0, tr - keep) : tr])
                del hist[:-keep]
        self._compiled_keys.add((int(t_pad), bool(capture_aux)))
        if self._runner_pools is not None:
            sync_device_pools(self._runner_pools, self.store)
        self._steps += 1
        return (smp[:tr], aux[:tr]) if capture_aux else smp[:tr]

    def warmup(self, buckets: Optional[Sequence[int]] = None, *, capture_aux: Any = False) -> List[int]:
        bks = tuple(buckets) if buckets is not None else self.spmd_cfg.prefill_token_buckets
        modes = (capture_aux,) if type(capture_aux) is bool else tuple(bool(m) for m in capture_aux)
        nc = 2 if self._aot is not None else 1
        mb = max(1, int(self.store.qsa_k[int(self.cfg.full_attn_layers[0])].shape[0])) if self.cfg.full_attn_layers else 1
        warmed = []
        for t in (int(b) for b in bks):
            dum = SegmentBatch((0,) * t, tuple(range(t)), (0,), (t,), (0, t), (tuple(i % mb for i in range(max(1, -(-t // self._page_tokens)))),), "prefill")
            for cap in modes:
                for _ in range(nc):
                    self.forward(dum, [0], capture_aux=cap)
            warmed.append(t)
        return warmed

    def stats(self) -> Dict[str, Any]:
        return {
            "mode": self.spmd_cfg.prefill_mode, "cp_size": self._cp_sz, "tp_size": self._tp_sz, "ep_size": self._ep_sz,
            "steps": self._steps, "compiled": sorted(self._compiled_keys),
            "layer_compile": self._layer_exec.stats(), "aot": self._aot.stats() if self._aot is not None else None,
        }


__all__ = ["Qwen38SpmdPrefill"]
