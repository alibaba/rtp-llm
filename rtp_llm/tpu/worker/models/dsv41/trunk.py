# -*- coding: utf-8 -*-
"""DeepSeek V4.1 SPMD per-layer compiled execution and TP20 JIT bucket runtime."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import linear, norms as base_norms, rope
from rtp_llm.tpu.worker.modules.hybrid.hyper_conn import mhc_collapse
from rtp_llm.tpu.worker.runtime import (
    aot_compile as aot,
    async_chain as achain,
    batch_meta as bm,
    compile_cache as cc,
    layer_compile as lcomp,
    spmd_mesh as sp,
)
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import Dsv41ModelParams, Dsv41SliceConfig
from .spmd_plan import (
    Dsv41SpmdPlan,
    _dsv41_phase_axes,
    _layer_spec_tree,
    _prefill_owner,
    _produce_compressed_kv,
    _select_two_level_topk,
    _spmd_layer_step,
    _yarn_cs,
    build_dsv41_spmd_plan,
    init_spmd_pools,
    shard_stage_weights,
)

def migrate_dp_pages_device(k_pool: Any, v_pool: Any, moves: Sequence[Tuple[int, int, int, int]], *, kv_ranks: int, ppr: int) -> Tuple[Any, Any]:
    del ppr
    if not moves or int(kv_ranks) <= 1:
        return k_pool, v_pool
    jax, _, jnp = sbind.require_worker_jax()
    sr, sp_, dr, dp = (jnp.asarray([m[i] for m in moves], jnp.int32) for i in range(4))
    if type(k_pool) is list:
        fn = aot.step_jit(jax, donate_argnums=(0,), out_shardings=k_pool[0].sharding)(lambda a, a0, a1, a2, a3: a.at[a2, a3].set(a[a0, a1]))
        return [fn(a, sr, sp_, dr, dp) for a in k_pool], [fn(a, sr, sp_, dr, dp) for a in v_pool]
    fn = aot.step_jit(jax, donate_argnums=(0,), out_shardings=k_pool.sharding)(lambda a, a0, a1, a2, a3: a.at[:, a2, a3].set(a[:, a0, a1]))
    return fn(k_pool, sr, sp_, dr, dp), fn(v_pool, sr, sp_, dr, dp)


def _record_block_owner(plan: Dsv41SpmdPlan, block_id: int, rank: int, local_p: int, ppr: int) -> None:
    plan.dp_block_map[int(block_id)] = plan.dp_by_rank[(int(rank), int(block_id))] = int(rank) * int(ppr) + int(local_p)
    plan.dp_used.setdefault(int(rank), {})[int(local_p)] = int(block_id)


def release_spmd_blocks(plan: Dsv41SpmdPlan, block_ids: Sequence[int]) -> None:
    ppr = int((plan.spmd_pools or {}).get("blocks_per_rank", 1))
    for b in block_ids:
        if (phys := plan.dp_block_map.pop(int(b), None)) is not None:
            r, lp = divmod(phys, ppr)
            plan.dp_by_rank.pop((r, int(b)), None)
            plan.dp_used.get(r, {}).pop(lp, None)


def _alloc_local_page(plan: Dsv41SpmdPlan, blk_id: int, rank: int, ppr: int) -> Tuple[int, Optional[Tuple[int, int, int, int]]]:
    if (rank, blk_id) in plan.dp_by_rank:
        return plan.dp_by_rank[(rank, blk_id)] % ppr, None
    used_r, lp = plan.dp_used.setdefault(rank, {}), blk_id % ppr
    if lp in used_r and used_r[lp] != blk_id:
        lp = next((i for i in range(ppr) if i not in used_r), lp)
    prev = plan.dp_block_map.get(blk_id)
    _record_block_owner(plan, blk_id, rank, lp, ppr)
    move = (prev // ppr, prev % ppr, rank, lp) if (prev is not None and (prev // ppr) != rank) else None
    return lp, move


def _dp_pack_slots(slots: Sequence[int], dp_size: int, min_total: int, *, unit: int = 1) -> Tuple[List[Tuple[int, int]], int, int]:
    cnts, locs = [0] * dp_size, []
    for s in slots:
        r = int(s) % dp_size if dp_size > 1 else 0
        locs.append((r, cnts[r]))
        cnts[r] += 1
    per_r = max(1, max(cnts), -(-int(min_total) // max(1, dp_size * unit)))
    return locs, per_r, per_r * dp_size


def _pad0(arr: Any, pad: int) -> Any:
    import numpy as np

    return np.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1)) if pad else arr


def _reorder_rows(arr: Any, prep: Mapping[str, Any]) -> Any:
    n_tok, inv, pidx = int(prep["n_tok"]), prep.get("inv_perm"), prep.get("packed_idx")
    if inv is not None:
        return arr[inv][:n_tok]
    return arr[pidx] if pidx is not None else arr[:n_tok]


def prepare_spmd_inputs(plan: Dsv41SpmdPlan, *, phase: str, params: Dsv41ModelParams, token_ids: Optional[Any] = None, hidden_in: Optional[Any] = None, stage_carry: Optional[Any] = None, positions: Any, valid_mask: Optional[Any] = None, block_tables: Optional[Any] = None, slot_indices: Optional[Any] = None, bucket_size: Optional[int] = None, is_first_stage: bool = True, has_mm_embeds: bool = False, has_prefix: bool = False, image_mask: Optional[Any] = None) -> Dict[str, Any]:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    mc, pools, pos_np = plan.mode_cfg, plan.spmd_pools, np.asarray(positions, dtype=np.int32).reshape(-1)
    n_tok, hc_mult, ppr, kv_ranks = int(pos_np.shape[0]), int(params.hc_mult), int(pools["blocks_per_rank"]), int(pools.get("kv_ranks", 1))
    val_np = np.ones((n_tok,), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).reshape(-1)
    use_h = (not is_first_stage) or bool(has_mm_embeds)
    if phase == "prefill":
        mesh, cp_sz, vpos = plan.prefill_mesh, int(mc.prefill_cp_size), pos_np[val_np]
        has_prefix = bool(has_prefix or (vpos.size > 0 and int(vpos.min()) > 0))
        owner_dp = int(slot_indices[0]) % max(1, int(mc.decode_dp_size)) if (kv_ranks > 1 and slot_indices is not None and len(slot_indices)) else 0
        moves: List[Tuple[int, int, int, int]] = []
        if block_tables is not None:
            bta, bt_loc = np.asarray(block_tables, dtype=np.int32), []
            for b in (bta[0] if bta.ndim >= 2 else bta.reshape(-1))[:ppr]:
                lp, mv = _alloc_local_page(plan, int(b), owner_dp, ppr)
                bt_loc.append(lp)
                if mv is not None and has_prefix:
                    moves.append(mv)
            bt_row = _pad0(np.asarray(bt_loc, dtype=np.int32), max(0, ppr - len(bt_loc)))
        else:
            bt_row = np.arange(ppr, dtype=np.int32)
        if moves:
            pools["k"], pools["v"] = migrate_dp_pages_device(pools["k"], pools["v"], moves, kv_ranks=kv_ranks, ppr=ppr)
        t_tgt = max(int(bucket_size or n_tok), n_tok)
        t_pad = (sp.cp_pad_len(t_tgt, cp_sz) if (t_tgt % (2 * cp_sz) == 0 or bucket_size is None) else ((t_tgt + cp_sz - 1) // cp_sz) * cp_sz) if cp_sz > 1 else t_tgt
        pad = t_pad - n_tok
        pos_p, val_p = _pad0(pos_np, pad), _pad0(val_np, pad)
        img_p = _pad0(np.zeros((n_tok,), dtype=bool) if image_mask is None else np.asarray(image_mask, dtype=bool).reshape(-1), pad)
        x_p = _pad0(np.asarray(hidden_in, np.float32) if use_h else np.asarray(token_ids, np.int32).reshape(-1), pad)
        c_p = _pad0(np.asarray(stage_carry, np.float32), pad) if stage_carry is not None else np.zeros((t_pad, hc_mult), np.float32)
        perm = sp.cp_zigzag_perm(t_pad, cp_sz) if (cp_sz > 1 and t_pad % (2 * cp_sz) == 0) else None
        if perm is not None:
            x_p, pos_p, val_p, img_p, c_p = x_p[perm], pos_p[perm], val_p[perm], img_p[perm], c_p[perm]
        sh1, sh2, rep = sp.make_sharding(mesh, ("cp",) if cp_sz > 1 else ()), sp.make_sharding(mesh, ("cp", None) if cp_sz > 1 else ()), sp.make_sharding(mesh, ())
        return {"x": jax.device_put(x_p, sh2 if use_h else sh1), "pos": jax.device_put(pos_p, sh1), "val": jax.device_put(val_p, sh1), "bt": jax.device_put(bt_row, rep), "owner_dp": jax.device_put(jnp.int32(owner_dp), rep), "carry": jax.device_put(c_p, sh2 if stage_carry is not None else rep), "image_mask": jax.device_put(img_p, sh1), "n_tok": n_tok, "t_pad": t_pad, "inv_perm": sp.cp_inv_perm(perm) if perm is not None else None, "has_prefix": has_prefix}
    mesh, dp_sz = plan.decode_mesh, max(1, int(mc.decode_dp_size))
    slots = list(range(n_tok)) if slot_indices is None else [int(s) for s in np.asarray(slot_indices, np.int32).reshape(-1)]
    bt_2d = np.tile(np.arange(ppr, dtype=np.int32)[None, :], (n_tok, 1)) if block_tables is None else np.asarray(block_tables, dtype=np.int32)
    bt_2d = bt_2d[None, :] if bt_2d.ndim == 1 else bt_2d
    rloc, b_pr, b_pad = _dp_pack_slots(slots, dp_sz, int(bucket_size or n_tok))
    x_src = np.asarray(hidden_in, np.float32) if use_h else np.asarray(token_ids, np.int32).reshape(-1)
    c_src = None if stage_carry is None else np.asarray(stage_carry, np.float32)
    x_p = np.zeros((b_pad, int(x_src.shape[-1])) if use_h else (b_pad,), dtype=x_src.dtype)
    pos_p, val_p, bt_p, c_p, pidx = np.zeros((b_pad,), np.int32), np.zeros((b_pad,), bool), np.zeros((b_pad, ppr), np.int32), np.zeros((b_pad, hc_mult), np.float32), np.zeros((n_tok,), np.int32)
    moves = []
    for i, (r, lr) in enumerate(rloc):
        dst = r * b_pr + lr
        pidx[i], pos_p[dst], val_p[dst], x_p[dst] = dst, pos_np[i], bool(val_np[i]), x_src[i]
        if c_src is not None:
            c_p[dst] = c_src[i]
        for j, b in enumerate(bt_2d[i][:ppr]):
            lp, mv = _alloc_local_page(plan, int(b), r if kv_ranks > 1 else 0, ppr)
            bt_p[dst, j] = lp
            if mv is not None:
                moves.append(mv)
    if moves:
        pools["k"], pools["v"] = migrate_dp_pages_device(pools["k"], pools["v"], moves, kv_ranks=kv_ranks, ppr=ppr)
    sh1, sh2, rep = sp.make_sharding(mesh, ("dp",) if dp_sz > 1 else ()), sp.make_sharding(mesh, ("dp", None) if dp_sz > 1 else ()), sp.make_sharding(mesh, ())
    return {"x": jax.device_put(x_p, sh2 if use_h else sh1), "pos": jax.device_put(pos_p, sh1), "val": jax.device_put(val_p, sh1), "bt": jax.device_put(bt_p, sh2), "owner_dp": jax.device_put(jnp.int32(0), rep), "carry": jax.device_put(c_p, sh2 if stage_carry is not None else rep), "n_tok": n_tok, "t_pad": b_pad, "packed_idx": pidx, "has_prefix": False}


def unpack_spmd_outputs(out_h: Any, carry_out: Any, aux_out: Any, prep: Mapping[str, Any], *, has_aux: bool, is_last_stage: bool) -> Dict[str, Any]:
    import numpy as np

    jax, _, _ = sbind.require_worker_jax()
    unp = lambda a: _reorder_rows(np.asarray(jax.device_get(a), dtype=np.float32), prep)
    return {
        "hidden": unp(out_h),
        **({"stage_carry": unp(carry_out)} if (not is_last_stage and carry_out is not None) else {}),
        **({"aux_hidden": unp(aux_out)} if (has_aux and aux_out is not None) else {}),
    }


def _swap_pools_mesh(plan: Dsv41SpmdPlan, kp: Any, vp: Any, gp: Tuple[Any, ...], to_prefill: bool) -> Tuple[Any, Any, Tuple[Any, ...]]:
    mc = plan.mode_cfg
    if not (mc.kv_layout == "page_sharded" and int(mc.decode_dp_size) > 1):
        return kp, vp, gp
    mesh = plan.prefill_mesh if to_prefill else plan.decode_mesh
    ax = ("cp" if int(mc.prefill_cp_size) > 1 else ("tp" if int(mc.prefill_tp_size) > 1 else None)) if to_prefill else "dp"
    ps = (ax, None, None, None) if ax else ()
    alias = lambda lst: [sp.zero_copy_mesh_alias(a, mesh, ps) for a in lst]
    return alias(kp), alias(vp), tuple(alias(g) for g in gp)


def _dsv41_layer_meta(plan: Dsv41SpmdPlan, phase: str) -> Tuple[Tuple[lcomp.LayerGroupSpec, ...], List[Dict[str, Any]]]:
    gm = plan.global_meta
    has_comp = bool(gm is not None and gm.get("has_comp"))
    layers = plan.prefill_layers if phase == "prefill" else plan.decode_layers
    gw_map = gm[phase] if has_comp else {}
    r2_i = {int(l): i for i, l in enumerate(gm["r2_comp_lids"])} if has_comp else {}
    r1_i = {int(l): i for i, l in enumerate(gm["r1_comp_lids"])} if has_comp else {}
    sigs, infos = [], []
    for idx_l, lid in enumerate(plan.layer_ids):
        lw, gw_l = layers[idx_l], (gw_map.get(lid) or {})
        ratio = int(gm["ratio_map"].get(lid, 0)) if has_comp else 0
        ksrc = gm["kv_src_map"].get(lid) if (has_comp and ratio > 0) else None
        is_kv_src = bool(has_comp and ratio > 0 and ksrc == lid and "compressor" in gw_l)
        uses_g = bool(has_comp and ratio > 0 and ksrc is not None and (ksrc in r2_i or ksrc in r1_i))
        isrc = gm["idx_src_map"].get(lid) if uses_g else None
        is_idx_src = bool(uses_g and isrc == lid and "indexer" in gw_l and "wq_b" in gw_l["indexer"])
        cand_mode = ("publish" if lid == gm["cand_src_lid"] else ("restricted" if lid > gm["cand_src_lid"] else "plain")) if is_idx_src else ("shared" if (uses_g and isrc is not None) else "none")
        sigs.append((ratio, is_kv_src, is_idx_src, cand_mode, "gate_bias_vl" in lw["ffn"], "sink" in lw["attn"]))
        infos.append({"idx": idx_l, "lid": int(lid), "ratio": ratio, "ksrc": ksrc, "is_kv_src": is_kv_src, "uses_g": uses_g, "isrc": isrc, "is_idx_src": is_idx_src, "cand_mode": cand_mode, "r2_i": r2_i.get(ksrc), "r1_i": r1_i.get(ksrc)})
    return lcomp.plan_layer_groups(tuple(sigs), max_cycle_period=1), infos


def run_spmd_stage_step(plan: Dsv41SpmdPlan, *, phase: str, params: Dsv41ModelParams, token_ids: Optional[Any] = None, hidden_in: Optional[Any] = None, stage_carry: Optional[Any] = None, positions: Any, valid_mask: Optional[Any] = None, block_tables: Optional[Any] = None, slot_indices: Optional[Any] = None, is_first_stage: bool = True, is_last_stage: bool = True, has_mm_embeds: bool = False, has_prefix: bool = False, capture_layer_ids: Sequence[int] = (), future_map: Any = None, image_mask: Optional[Any] = None, jit_cache: Optional[Dict[Any, Callable[..., Any]]] = None, aot_disp: Optional[aot.AotDispatcher] = None, bucket_size: Optional[int] = None, compile_counter: Optional[Callable[[], None]] = None, return_device: bool = False) -> Dict[str, Any]:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    prep = prepare_spmd_inputs(plan, phase=phase, params=params, token_ids=token_ids, hidden_in=hidden_in, stage_carry=stage_carry, positions=positions, valid_mask=valid_mask, block_tables=block_tables, slot_indices=slot_indices, bucket_size=bucket_size, is_first_stage=is_first_stage, has_mm_embeds=has_mm_embeds, has_prefix=has_prefix, image_mask=image_mask)
    mc = plan.mode_cfg
    mesh, is_pre, cp_sz, dp_sz, tp_sz, cp_ax, tp_ax, ep_on, ep_ax, row_ax, _, pool_sp = _dsv41_phase_axes(plan, phase)
    gm, has_comp = plan.global_meta, bool(plan.global_meta is not None and plan.global_meta.get("has_comp"))
    has_carry = stage_carry is not None and not is_first_stage
    has_fmap = future_map is not None and is_first_stage and not has_mm_embeds
    has_pfx = bool(prep["has_prefix"])
    stage_lids, cap_t, t_pad = list(plan.layer_ids), tuple(int(i) for i in capture_layer_ids), int(prep["t_pad"])
    lid_to_pos = {int(l): i for i, l in enumerate(stage_lids)}
    cap_positions = tuple(lid_to_pos[i] for i in cap_t if i in lid_to_pos)
    hc_mult, hid, eps = int(params.hc_mult), int(params.hidden_size), float(params.rms_norm_eps)
    r1 = P(row_ax) if row_ax else P()
    r2 = P(row_ax, None) if row_ax else P()
    r3 = P(row_ax, None, None) if row_ax else P()
    bt_sp = P() if is_pre else (P(row_ax, None) if row_ax else P())
    if plan.layer_exec is None:
        plan.layer_exec = lcomp.CompiledLayerExecutor(jax=jax, aot_dispatcher=aot_disp, label="dsv41")
    elif aot_disp is not None and plan.layer_exec.aot is None:
        plan.layer_exec.aot = aot_disp
    lex, rep = plan.layer_exec, sp.make_sharding(mesh, ())
    kp, vp, gp = _swap_pools_mesh(plan, plan.spmd_pools["k"], plan.spmd_pools["v"], tuple(plan.spmd_pools.get("global_pools") or ()), to_prefill=is_pre)
    gp_mut = [list(g) for g in gp] if has_comp else []
    emb_d = (sp.zero_copy_mesh_alias(plan.embed, mesh, ()) if phase == "decode" else plan.embed) if plan.embed is not None else jax.device_put(jnp.zeros((1, hid), jnp.float32), rep)
    fn_d = (sp.zero_copy_mesh_alias(plan.final_norm, mesh, ()) if phase == "prefill" else plan.final_norm) if plan.final_norm is not None else jax.device_put(jnp.ones((hid,), jnp.float32), rep)

    def _wrap_smap(body: Callable[..., Any], in_sp: Tuple[Any, ...], out_sp: Any) -> Callable[..., Any]:
        def _call(*args: Any) -> Any:
            if compile_counter is not None:
                compile_counter()
            return sp.shard_map_compat(jax, body, mesh=mesh, in_specs=in_sp, out_specs=out_sp)(*args)

        return _call

    emb_key = ("embed", phase, t_pad, is_first_stage, has_carry, has_fmap, has_mm_embeds, has_comp)

    def _build_emb() -> Callable[..., Any]:
        in_sp = (r1 if (is_first_stage and not has_mm_embeds) else r2, r1, r1, r2 if has_carry else P()) + ((P(),) if has_fmap else ()) + (P(),)
        out_sp = (r3, r2, r2, r2, r2, r2, P(), P()) if has_comp else (r3, r2, r2, r2)

        def _eb(x_l: Any, pos_l: Any, val_l: Any, c_l: Any, *rest: Any) -> Tuple[Any, ...]:
            on_tpu = str(jax.default_backend()) == "tpu"
            fmap_l, emb_l = (rest[0], rest[1]) if has_fmap else (None, rest[0])
            if is_first_stage:
                emb_r = (x_l.astype(jnp.bfloat16) if on_tpu else x_l.astype(emb_l.dtype)) if has_mm_embeds else (lambda tk: emb_l[tk].astype(jnp.bfloat16) if on_tpu else emb_l[tk])(achain.resolve_future_token_ids(x_l, fmap_l) if has_fmap else x_l)
                res = jnp.broadcast_to(emb_r[:, None, :], (emb_r.shape[0], hc_mult, hid))
                prev_m = jnp.zeros((emb_r.shape[0], hc_mult), jnp.float32).at[:, 0].set(jnp.float32(1.0))
            else:
                xr = x_l.astype(jnp.bfloat16) if on_tpu else x_l
                res = xr.reshape(xr.shape[0], hc_mult, hid) if (xr.ndim == 2 and int(xr.shape[-1]) == hc_mult * hid) else xr
                prev_m = c_l if has_carry else jnp.zeros((res.shape[0], hc_mult), jnp.float32).at[:, 0].set(jnp.float32(1.0))
            cos0, sin0 = rope.rope_cos_sin(pos_l, int(params.qk_rope_head_dim), float(params.rope_theta), jnp=jnp)
            if not has_comp:
                return res, prev_m, cos0, sin0
            cos1, sin1 = _yarn_cs(pos_l, params, jnp)
            pos_f, val_f = (lax.all_gather(pos_l, cp_ax, axis=0, tiled=True), lax.all_gather(val_l, cp_ax, axis=0, tiled=True)) if (is_pre and cp_ax is not None and cp_sz > 1) else (pos_l, val_l)
            return res, prev_m, cos0, sin0, cos1, sin1, pos_f, val_f

        return _wrap_smap(_eb, in_sp, out_sp)

    emb_head = (prep["x"], prep["pos"], prep["val"], prep["carry"]) + ((future_map,) if has_fmap else ())
    lex.get_or_build(emb_key, _build_emb)
    emb_out = lex.call_executable(emb_key, (*emb_head, emb_d), aot_head=emb_head, aot_stable=emb_d, aot_tail=())
    res, prev_m, cos0, sin0 = emb_out[:4]
    cos1, sin1, pos_f, val_f = emb_out[4:] if has_comp else (cos0, sin0, None, None)
    layers_w = plan.prefill_layers if is_pre else plan.decode_layers
    groups, infos = _dsv41_layer_meta(plan, phase)
    bkey_base = (t_pad, has_pfx)
    if not has_comp:
        sh_args = (prep["pos"], prep["val"], prep["bt"], prep["owner_dp"], cos0, sin0) + ((prep["image_mask"],) if is_pre else ())
        sh_sp = (r1, r1, bt_sp, P(), r2, r2) + ((r1,) if is_pre else ())

        def _build_swa_grp(grp: lcomp.LayerGroupSpec) -> Callable[..., Any]:
            idx0 = grp.layer_indices[0]
            lw_sp = _layer_spec_tree(layers_w[idx0], tp_ax=tp_ax, ep_ax=ep_ax, tp_sz=tp_sz, ep_on=ep_on, o_groups=int(params.o_groups))

            def _lb(h_c: Tuple[Any, Any], st: Tuple[Any, Any], lw_l: Any, *sa: Any) -> Tuple[Tuple[Any, Any], Tuple[Any, Any]]:
                pos_l, val_l, bt_l, own_l, c0, s0 = sa[:6]
                img_l = sa[6] if is_pre else None
                nr, npm, nkl, nvl = _spmd_layer_step(h_c[0], h_c[1], lw_l, st[0], st[1], pos_l, val_l, bt_l, own_l, cos_sin=(c0, s0), params=params, mc=mc, phase=phase, cp_ax=cp_ax, tp_ax=tp_ax, ep_ax=ep_ax, comb_gated=bool(plan.mhc_comb_gated), router_topk=plan.router_topk, has_prefix=has_pfx, image_mask=img_l)
                return (nr, npm), (nkl, nvl)

            return _wrap_smap(_lb, ((r3, r2), (pool_sp, pool_sp), lw_sp, *sh_sp), ((r3, r2), (pool_sp, pool_sp)))

        (res, prev_m), aux_out = lex.run_groups(
            (res, prev_m),
            groups,
            phase=f"layer_{phase}",
            bucket_key=bkey_base,
            get_group_weights=lambda g: layers_w[g.layer_indices[0]],
            get_group_state=lambda g: (kp[g.layer_indices[0]], vp[g.layer_indices[0]]),
            set_group_state=lambda g, st: (kp.__setitem__(g.layer_indices[0], st[0]), vp.__setitem__(g.layer_indices[0], st[1])) and None,
            build_group_fn=_build_swa_grp,
            shared_args=sh_args,
            donate_argnums=(1,),
            aux_layers=cap_positions,
        )
    else:
        gw_map, aux_out, g_cache, tk_cache, cand_bm = gm[phase], {}, {}, {}, None
        rax = cp_ax if cp_ax is not None else tp_ax
        g_sp = P() if is_pre else P(row_ax, None, None)
        tk_sp = P(row_ax, None) if row_ax else P()

        def _gather_g(g_p: Any, i_p: Any, bt_l: Any, own_l: Any) -> Tuple[Any, Any]:
            if is_pre:
                is_o, lr, shd = _prefill_owner(g_p, own_l, mc, rax)
                go, io = g_p[lr, bt_l].reshape(-1, int(params.head_dim)), i_p[lr, bt_l].reshape(-1, int(params.indexer_head_dim))
                return (lax.psum(jnp.where(is_o, go.astype(jnp.float32), 0.0), rax).astype(go.dtype) if shd else go, lax.psum(jnp.where(is_o, io.astype(jnp.float32), 0.0), rax).astype(io.dtype) if shd else io)
            return g_p[0, bt_l].reshape(int(bt_l.shape[0]), -1, int(params.head_dim)), i_p[0, bt_l].reshape(int(bt_l.shape[0]), -1, int(params.indexer_head_dim))

        for grp in groups:
            idx = grp.layer_indices[0]
            info = infos[idx]
            lid, ratio, ksrc, is_kv_src, uses_g, isrc, is_idx_src, cand_mode = info["lid"], info["ratio"], info["ksrc"], info["is_kv_src"], info["uses_g"], info["isrc"], info["is_idx_src"], info["cand_mode"]
            if uses_g and not is_kv_src and ksrc not in g_cache:
                pg, pi, li = (0, 2, info["r2_i"]) if info["r2_i"] is not None else (1, 3, info["r1_i"])
                g_cache[ksrc] = lex.run_stage(("gather_g", phase, t_pad, ratio), lambda: _wrap_smap(_gather_g, (pool_sp, pool_sp, bt_sp, P()), (g_sp, g_sp)), (gp_mut[pg][li], gp_mut[pi][li], prep["bt"], prep["owner_dp"]))
            lw_i, gw_l = layers_w[idx], (gw_map.get(lid) or {})
            w_in: Any = (lw_i, gw_l) if (is_kv_src or is_idx_src) else lw_i
            if is_kv_src and ratio == 2:
                li = info["r2_i"]
                st_in: Tuple[Any, ...] = (kp[idx], vp[idx], gp_mut[0][li], gp_mut[2][li], gp_mut[4][li])
            elif is_kv_src and ratio == 1:
                li = info["r1_i"]
                st_in = (kp[idx], vp[idx], gp_mut[1][li], gp_mut[3][li])
            else:
                st_in = (kp[idx], vp[idx])
            use_gctx = bool(uses_g and not is_kv_src and ksrc in g_cache)
            use_cbm = bool(is_idx_src and cand_mode == "restricted" and cand_bm is not None)
            use_stk = bool(uses_g and not is_idx_src and isrc in tk_cache and tk_cache[isrc][0] is not None)
            extra_c: List[Any] = []
            extra_sp: List[Any] = []
            if use_gctx:
                extra_c.extend(g_cache[ksrc])
                extra_sp.extend([g_sp, g_sp])
            if use_cbm:
                extra_c.append(cand_bm)
                extra_sp.append(tk_sp)
            if use_stk:
                extra_c.extend(tk_cache[isrc])
                extra_sp.extend([tk_sp, tk_sp])
            sh_c = (prep["pos"], prep["val"], prep["bt"], prep["owner_dp"], cos0, sin0, cos1, sin1, pos_f, val_f) + ((prep["image_mask"],) if is_pre else ()) + tuple(extra_c)
            sh_sp_c = (r1, r1, bt_sp, P(), r2, r2, r2, r2, P(), P()) + ((r1,) if is_pre else ()) + tuple(extra_sp)
            lkey = (f"layer_{phase}", grp.sig, (t_pad, has_pfx, use_gctx, use_cbm, use_stk))

            def _build_comp_grp() -> Callable[..., Any]:
                lw_sp = _layer_spec_tree(lw_i, tp_ax=tp_ax, ep_ax=ep_ax, tp_sz=tp_sz, ep_on=ep_on, o_groups=int(params.o_groups))
                w_sp_i: Any = (lw_sp, jax.tree_util.tree_map(lambda _: P(), gw_l)) if (is_kv_src or is_idx_src) else lw_sp
                st_sp = (pool_sp,) * len(st_in)

                def _cb(h_c: Tuple[Any, Any], st: Tuple[Any, ...], wi: Any, *sa: Any) -> Tuple[Any, ...]:
                    r_in, pm_in = h_c
                    lw_l, gwl = wi if (is_kv_src or is_idx_src) else (wi, {})
                    pos_l, val_l, bt_l, own_l, c0, s0, c1, s1, pf, vf = sa[:10]
                    ci = 10
                    img_l = sa[ci] if is_pre else None
                    ci += int(is_pre)
                    g_ctx, i_ctx = (sa[ci], sa[ci + 1]) if use_gctx else (None, None)
                    ci += 2 if use_gctx else 0
                    cb_in = sa[ci] if use_cbm else None
                    ci += int(use_cbm)
                    tk_i, tk_v = (sa[ci], sa[ci + 1]) if use_stk else (None, None)
                    hp, st_out = None, list(st)
                    if is_kv_src:
                        cd = {**gwl["compressor"], **{k: v for k, v in (gwl.get("indexer") or {}).items() if k in ("wk", "k_norm")}}
                        hp = base_norms.rms_norm(mhc_collapse(r_in, pm_in), lw_l["norms"]["attn_norm"], eps=eps, cast_before_scale=True)
                        gn, in_, cn = _produce_compressed_kv(hp, cd, st[2], st[3], st[4] if ratio == 2 else st[2], pos_l, val_l, pf, vf, bt_l, own_l, ratio=ratio, params=params, mc=mc, phase=phase, cp_ax=cp_ax, tp_ax=tp_ax)
                        st_out[2], st_out[3] = gn, in_
                        if ratio == 2:
                            st_out[4] = cn
                        g_ctx, i_ctx = _gather_g(gn, in_, bt_l, own_l)
                    pub_o = None
                    if is_idx_src:
                        hp = hp if hp is not None else base_norms.rms_norm(mhc_collapse(r_in, pm_in), lw_l["norms"]["attn_norm"], eps=eps, cast_before_scale=True)
                        qai = base_norms.rms_norm(linear.fast_linear_tpu(hp, lw_l["attn"]["wq_a"], lw_l["attn"].get("wq_a_scale")), lw_l["attn"]["q_norm"], eps=eps, cast_before_scale=True)
                        tk_i, tk_v, pub_o = _select_two_level_topk(hp, qai, gwl["indexer"], i_ctx, c1, s1, pos_l, val_l, ratio=ratio, params=params, phase=phase, cand_mode=cand_mode, cand_bitmap=cb_in)
                    nr, npm, st_out[0], st_out[1] = _spmd_layer_step(r_in, pm_in, lw_l, st_out[0], st_out[1], pos_l, val_l, bt_l, own_l, cos_sin=(c0, s0), params=params, mc=mc, phase=phase, cp_ax=cp_ax, tp_ax=tp_ax, ep_ax=ep_ax, comb_gated=bool(plan.mhc_comb_gated), router_topk=plan.router_topk, has_prefix=has_pfx, image_mask=img_l, g_ctx=g_ctx, topk_idx=tk_i, topk_val=tk_v, ratio=ratio)
                    meta_o: List[Any] = []
                    if is_kv_src:
                        meta_o.extend([g_ctx, i_ctx])
                    if is_idx_src:
                        meta_o.extend([tk_i, tk_v, pub_o])
                    return (nr, npm), tuple(st_out), tuple(meta_o)

                out_m: List[Any] = []
                if is_kv_src:
                    out_m.extend([g_sp, g_sp])
                if is_idx_src:
                    out_m.extend([tk_sp, tk_sp, tk_sp])
                return _wrap_smap(_cb, ((r3, r2), st_sp, w_sp_i, *sh_sp_c), ((r3, r2), st_sp, tuple(out_m)))

            lex.get_or_build(lkey, _build_comp_grp, donate_argnums=(1,))
            (res, prev_m), st_new, meta_o = lex.call_executable(lkey, ((res, prev_m), st_in, w_in, *sh_c))
            kp[idx], vp[idx] = st_new[0], st_new[1]
            if is_kv_src and ratio == 2:
                li = info["r2_i"]
                gp_mut[0][li], gp_mut[2][li], gp_mut[4][li] = st_new[2], st_new[3], st_new[4]
            elif is_kv_src and ratio == 1:
                li = info["r1_i"]
                gp_mut[1][li], gp_mut[3][li] = st_new[2], st_new[3]
            mi = 0
            if is_kv_src:
                g_cache[lid] = (meta_o[0], meta_o[1])
                mi = 2
            if is_idx_src:
                tk_cache[lid] = (meta_o[mi], meta_o[mi + 1])
                if meta_o[mi + 2] is not None:
                    cand_bm = meta_o[mi + 2]
            if idx in cap_positions:
                aux_out[idx] = (res, prev_m)

    fn_key = ("final_norm", phase, t_pad, is_last_stage, len(cap_positions))

    def _build_fn() -> Callable[..., Any]:
        in_sp = (r3, r2) + (r3,) * len(cap_positions) + (P(),)

        def _fb(r_in: Any, pm_in: Any, *rest: Any) -> Tuple[Any, Any, Any]:
            caps_in, fn_l = rest[:-1], rest[-1]
            aux_o = jnp.concatenate([c.astype(jnp.float32).mean(axis=1).astype(c.dtype) for c in caps_in], axis=-1) if caps_in else jnp.zeros((r_in.shape[0], 1), jnp.float32)
            out_h, carry_o = (base_norms.rms_norm(mhc_collapse(r_in, pm_in), fn_l, eps=eps, cast_before_scale=True), jnp.zeros((r_in.shape[0], hc_mult), jnp.float32)) if is_last_stage else (r_in.reshape(r_in.shape[0], hc_mult * hid), pm_in)
            return out_h, carry_o, aux_o

        return _wrap_smap(_fb, in_sp, (r2, r2, r2))

    fn_head = (res, prev_m) + tuple(aux_out[pos][0] for pos in cap_positions)
    lex.get_or_build(fn_key, _build_fn)
    out_h, carry_o, aux_o = lex.call_executable(fn_key, (*fn_head, fn_d), aot_head=fn_head, aot_stable=fn_d, aot_tail=())
    if jit_cache is not None:
        jit_cache[(phase, t_pad, is_first_stage, is_last_stage, has_carry, has_fmap, has_mm_embeds, has_pfx, cap_t)] = lex
    kp_n, vp_n, gp_n = _swap_pools_mesh(plan, kp, vp, tuple(gp_mut) if has_comp else (), to_prefill=False) if is_pre else (kp, vp, tuple(gp_mut) if has_comp else ())
    plan.spmd_pools["k"], plan.spmd_pools["v"] = kp_n, vp_n
    if gp_n:
        plan.spmd_pools["global_pools"] = gp_n
    has_aux = bool(cap_positions)
    if return_device:
        return {"hidden_dev": out_h, "carry_dev": None if is_last_stage else carry_o, "aux_dev": aux_o if has_aux else None, "prep": prep}
    return unpack_spmd_outputs(out_h, carry_o, aux_o, prep, has_aux=has_aux, is_last_stage=is_last_stage)


@dataclass(frozen=True)
class Tp20JitConfig:
    enabled: bool = False
    decode_buckets: Tuple[int, ...] = (4, 8, 16)
    prefill_token_buckets: Tuple[int, ...] = (128, 256, 512)
    warmup_matrix: bool = False
    aot_dispatch: bool = False


def resolve_tp20_jit_config(cfg_map: Optional[Mapping[str, Any]]) -> Tp20JitConfig:
    m = cfg_map or {}
    return Tp20JitConfig(
        bool(m.get("tp20_jit_buckets") or m.get("enable_cuda_graph") or m.get("warmup_matrix")),
        tuple(bm.positive_buckets(m.get("decode_buckets") or (4, 8, 16), "decode_buckets")),
        tuple(bm.positive_buckets(m.get("prefill_token_buckets") or (128, 256, 512), "prefill_token_buckets")),
        bool(m.get("warmup_matrix", False)),
        bool(aot.aot_dispatch_enabled(m).value),
    )


def ensure_stage_plan_for_tp20(cfg_map: Mapping[str, Any], *, layer_weights: Sequence[Mapping[str, Any]], embed: Any, final_norm: Any, lm_head: Any = None, params: Dsv41ModelParams, num_blocks: int, block_size: int, slice_cfg: Optional[Dsv41SliceConfig] = None, moe_bind: Optional[Mapping[int, Mapping[str, Any]]] = None) -> Dsv41SpmdPlan:
    plan = build_dsv41_spmd_plan(cfg_map)
    shard_stage_weights(plan, layer_weights, embed=embed, final_norm=final_norm, lm_head=lm_head, params=params, slice_cfg=slice_cfg, moe_bind=moe_bind)
    init_spmd_pools(plan, params, blocks_per_rank=int(num_blocks), block_size=int(block_size), slice_cfg=slice_cfg)
    return plan


class Dsv41Tp20JitRuntime:
    def __init__(self, plan: Dsv41SpmdPlan, params: Dsv41ModelParams, cfg: Tp20JitConfig, *, cfg_map: Mapping[str, Any], is_first_stage: bool = True, is_last_stage: bool = True, capture_layer_ids: Sequence[int] = (), has_future_map: bool = False) -> None:
        self.plan, self.params, self.cfg = plan, params, cfg
        self.is_first_stage, self.is_last_stage = bool(is_first_stage), bool(is_last_stage)
        self.capture_layer_ids, self.has_future_map = tuple(int(i) for i in capture_layer_ids), bool(has_future_map)
        self._jit_cache: Dict[Any, Callable[..., Any]] = {}
        self._aot = plan.spmd_exec.aot if (plan.spmd_exec is not None and plan.spmd_exec.aot is not None) else (aot.AotDispatcher() if cfg.aot_dispatch else None)
        self.compile_count = self.hit_count = 0
        self.warmup_done = False
        self.warmup_buckets: List[Tuple[str, int]] = []
        if plan.layer_exec is None:
            plan.layer_exec = lcomp.CompiledLayerExecutor(aot_dispatcher=self._aot, label="dsv41")
        elif self._aot is not None and plan.layer_exec.aot is None:
            plan.layer_exec.aot = self._aot
        self._layer_exec = plan.layer_exec
        self._compile_cache = cc.CompileCacheManager.from_runner_config(cfg_map, model_dir=str(cfg_map.get("model_path") or ""), buckets=list(cfg.decode_buckets), pages_per_seq=int((plan.spmd_pools or {}).get("blocks_per_rank", 4)), num_layers=len(plan.layer_ids), page_size=int((plan.spmd_pools or {}).get("block_size", 16)))
        self._compile_cache.setup()

    @property
    def layer_exec(self) -> lcomp.CompiledLayerExecutor:
        return self._layer_exec

    def _on_compile(self) -> None:
        self.compile_count += 1

    def warmup(self, future_map: Any = None) -> None:
        import numpy as np

        hid, hc, ppr = int(self.params.hidden_size), int(self.params.hc_mult), int(self.plan.spmd_pools["blocks_per_rank"])
        cap_opts = [self.capture_layer_ids, ()] if self.capture_layer_ids else [()]
        for phase, buckets in (("prefill", self.cfg.prefill_token_buckets), ("decode", self.cfg.decode_buckets)):
            for b in buckets:
                for caps in cap_opts:
                    run_spmd_stage_step(
                        self.plan,
                        phase=phase,
                        params=self.params,
                        token_ids=np.zeros((b,), np.int32) if self.is_first_stage else None,
                        hidden_in=None if self.is_first_stage else np.zeros((b, hc * hid), np.float32),
                        stage_carry=None if self.is_first_stage else np.full((b, hc), 1.0 / hc, np.float32),
                        positions=np.arange(b, dtype=np.int32) if phase == "prefill" else np.zeros((b,), np.int32),
                        valid_mask=np.zeros((b,), dtype=bool),
                        block_tables=np.zeros((1 if phase == "prefill" else b, ppr), np.int32),
                        slot_indices=np.zeros((1,), np.int32) if phase == "prefill" else np.arange(b, dtype=np.int32),
                        is_first_stage=self.is_first_stage,
                        is_last_stage=self.is_last_stage,
                        capture_layer_ids=caps,
                        future_map=(future_map if (phase == "decode" and self.has_future_map) else None),
                        jit_cache=self._jit_cache,
                        aot_disp=self._aot,
                        bucket_size=b,
                        compile_counter=self._on_compile,
                    )
                self.warmup_buckets.append((phase, int(b)))
        for k in ("k", "v"):
            self.plan.spmd_pools[k] = [sp.zero_array_preserving_sharding(a) for a in self.plan.spmd_pools[k]]
        if self.plan.spmd_pools.get("global_pools") is not None:
            self.plan.spmd_pools["global_pools"] = tuple([sp.zero_array_preserving_sharding(a) for a in g] for g in self.plan.spmd_pools["global_pools"])
        self.plan.dp_block_map.clear()
        self.plan.dp_by_rank.clear()
        self.plan.dp_used.clear()
        self.warmup_done = True

    def run(self, *, phase: str, token_ids: Optional[Any], hidden_in: Optional[Any], stage_carry: Optional[Any], positions: Any, valid_mask: Optional[Any] = None, block_tables: Optional[Any] = None, slot_indices: Optional[Any] = None, has_mm_embeds: bool = False, has_prefix: bool = False, capture_aux: bool = False, future_map: Any = None, image_mask: Optional[Any] = None, return_device: bool = False) -> Dict[str, Any]:
        n = len(positions)
        buckets = self.cfg.prefill_token_buckets if phase == "prefill" else self.cfg.decode_buckets
        c0 = self.compile_count
        out = run_spmd_stage_step(self.plan, phase=phase, params=self.params, token_ids=token_ids, hidden_in=hidden_in, stage_carry=stage_carry, positions=positions, valid_mask=valid_mask, block_tables=block_tables, slot_indices=slot_indices, is_first_stage=self.is_first_stage, is_last_stage=self.is_last_stage, has_mm_embeds=has_mm_embeds, has_prefix=has_prefix, capture_layer_ids=self.capture_layer_ids if capture_aux else (), future_map=future_map, image_mask=image_mask, jit_cache=self._jit_cache, aot_disp=self._aot, bucket_size=next((int(b) for b in buckets if int(b) >= n), n), compile_counter=self._on_compile, return_device=return_device)
        if self.compile_count == c0:
            self.hit_count += 1
        return out

    def state(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "decode_buckets": list(self.cfg.decode_buckets),
            "prefill_token_buckets": list(self.cfg.prefill_token_buckets),
            "compile_count": self.compile_count,
            "hit_count": self.hit_count,
            "compiled_keys": len(self._layer_exec._jitted),
            "layer_compile": self._layer_exec.stats(),
            "warmup_done": self.warmup_done,
            "warmup_buckets": list(self.warmup_buckets),
            "aot_dispatch": self.cfg.aot_dispatch,
            "aot_stats": self._aot.stats() if self._aot is not None else None,
            "compile_cache": self._compile_cache.stats(),
        }


def run_multibatch_prefill(step_fn: Callable[..., Dict[str, Any]], *, cu_q: Sequence[int], token_ids: Optional[Any], hidden_in: Optional[Any], stage_carry: Optional[Any], positions: Any, block_tables: Any, slot_indices: Optional[Any], image_mask: Optional[Any] = None) -> Dict[str, Any]:
    import numpy as np

    tok_a, h_a, c_a, pos_a, bt_a, im_a = (None if x is None else np.asarray(x) for x in (token_ids, hidden_in, stage_carry, positions, block_tables, image_mask))
    hs, cs, ax = [], [], []
    for i in range(len(cu_q) - 1):
        lo, hi = int(cu_q[i]), int(cu_q[i + 1])
        out = step_fn(token_ids=None if tok_a is None else tok_a[lo:hi], hidden_in=None if h_a is None else h_a[lo:hi], stage_carry=None if c_a is None else c_a[lo:hi], positions=pos_a[lo:hi], block_tables=bt_a[i : i + 1], slot_indices=[int(slot_indices[i]) if slot_indices is not None else i], image_mask=None if im_a is None else im_a[lo:hi])
        hs.append(out["hidden"])
        if "stage_carry" in out:
            cs.append(out["stage_carry"])
        if "aux_hidden" in out:
            ax.append(out["aux_hidden"])
    return {"hidden": np.concatenate(hs, axis=0), **({"stage_carry": np.concatenate(cs, axis=0)} if cs else {}), **({"aux_hidden": np.concatenate(ax, axis=0)} if ax else {})}
