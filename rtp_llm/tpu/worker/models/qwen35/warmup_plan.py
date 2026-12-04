# -*- coding: utf-8 -*-
"""Parallel, deduplicated, exec-disk-cached warmup planners for Qwen3.5 (L3, typed)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import PrefillWarmupPlan
from rtp_llm.tpu.worker.runtime import aot_compile, layer_compile, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import prewarm_mixed_gather_for_sds
from rtp_llm.tpu.worker.models.qwen35.pools import (
    StackedGdnStates, _cached_gather_bucket_fn, _cached_gather_merge_fn, _cached_gather_to_bucket_fn, _cached_zero_fn,
    _prepare_per_layer_gdn_in, extract_gdn_single_row, prewarm_gdn_state_helpers,
)

__all__ = ["DecodeBucketWarmupDesc", "PrefillBucketWarmupDesc", "Qwen35WarmupResult", "run_qwen35_precompile_plan"]


@dataclass(frozen=True)
class DecodeBucketWarmupDesc:
    bb: int
    pps: int
    stage_entry: bool
    dp_size: int
    dp_axis: Optional[str]


@dataclass(frozen=True)
class PrefillBucketWarmupDesc:
    tb: int
    pps: int
    stage_entry: bool
    s_max: int
    cp_size: int
    tap_slots: int


@dataclass(frozen=True)
class Qwen35WarmupResult:
    prefill_buckets: Tuple[int, ...]
    decode_buckets: Tuple[int, ...]
    prefill_stage_keys: int
    decode_stage_keys: int
    aot_registered: int


def _eff_workers(workers: int) -> int:
    return int(workers) if int(workers) > 0 else aot_compile.default_precompile_workers()


def _compiled_out_sds(jax: Any, comp: Any) -> Any:
    if "out_info" in dir(comp):
        return comp.out_info
    if "_executable" in dir(comp) and "out_avals" in dir(comp._executable):
        py_exe = comp._executable
        leaves = [
            jax.ShapeDtypeStruct(tuple(int(d) for d in av.shape), av.dtype, sharding=osh)
            for av, osh in zip(py_exe.out_avals, py_exe._out_shardings)
        ]
        return jax.tree_util.tree_unflatten(comp.out_tree, leaves)
    return jax.tree_util.tree_unflatten(
        comp.out_tree,
        [jax.ShapeDtypeStruct(tuple(int(d) for d in av.shape), av.dtype, sharding=osh) for av, osh in zip(comp.out_avals, comp.output_shardings)],
    )


def _warm_decode_branch(
    ex: Any, decode_buckets: Sequence[int], *, dec_pps: int, se: bool, eff_w: int, use_disk_cache: bool, jax: Any, jnp: Any, np: Any,
) -> Tuple[Tuple[int, ...], int]:
    sds = jax.ShapeDtypeStruct
    mesh, dp_s, dax, tok_sh, bt_sh = ex._dec_sharding()
    wv_d, _ = ex.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=False)
    emb_d, layers_d, fw_d, _, _ = wv_d
    valid_b = tuple(int(b) for b in decode_buckets if not (dp_s > 1 and int(b) % dp_s != 0))
    if not valid_b:
        return (), 0

    tp_ax = "tp" if ("tp" in mesh.axis_names and ex.tp_size > 1) else None
    c_sh, r_sh = rt_mesh.make_sharding(mesh, (dax, tp_ax, None)), rt_mesh.make_sharding(mesh, (dax, tp_ax, None, None))
    cdim, km1 = ex.cfg.gdn_conv_dim, max(0, ex.cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = ex.cfg.linear_num_value_heads, ex.cfg.linear_key_head_dim, ex.cfg.linear_value_head_dim
    dec_kv_sh = rt_mesh.make_sharding(mesh, tuple(ex.kv.decode_spec))
    kv_sds = [sds(tuple(int(d) for d in ex.kv.layer_for_mesh(fi, is_prefill=False).shape), ex.kv.layers[fi].dtype, sharding=dec_kv_sh) for fi in range(ex._p_full)]
    has_full = ex._p_full > 0
    rw = int(ex._warmup_verify_rw) if "_warmup_verify_rw" in dir(ex) else 1
    warm_aux = "_warmup_capture_aux" in dir(ex) and bool(ex._warmup_capture_aux)
    verify_qs = tuple(sorted({q for q in (min(4, rw), min(4, rw + 1), *( (5,) if rw >= 5 else () )) if q > 1})) if (warm_aux and rw >= 2) else ()
    ex._warmed_verify_qs = verify_qs
    s1_jobs: List[layer_compile.StagePrecompileJob] = []
    s1_seen: Set[Any] = set()
    s1_meta: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
    for bb in valid_b:
        for q_v in (1, *verify_qs):
            tb_v = bb * q_v
            ek, efn = ex._get_embed_fn(is_prefill=False, tb=tb_v, stage_entry=se)
            s1_meta[(bb, q_v)] = (ek, (None, None))
            if ek in s1_seen:
                continue
            s1_seen.add(ek)
            ent_sds = sds((tb_v, ex.cfg.hidden_size), jnp.bfloat16, sharding=bt_sh) if se else sds((tb_v,), jnp.int32, sharding=tok_sh)
            pos_sds = sds((tb_v,), jnp.int32, sharding=tok_sh) if has_full else None
            s1_meta[(bb, q_v)] = (ek, (ent_sds, pos_sds))
            s1_jobs.append(layer_compile.StagePrecompileJob(ek, efn, (ent_sds, pos_sds, emb_d), aot_split=layer_compile.StageAotSplit((ent_sds, pos_sds), emb_d, ())))
    s1_built = ex._layer_exec.precompile_stage_jobs(s1_jobs, label="qwen35_decode:embed", workers=eff_w, use_exec_disk_cache=use_disk_cache)

    cu_sh = rt_mesh.make_sharding(mesh, (dax,)) if dax else ex._rep_dec
    use_pool = ex.gdn_pool is not None and ex._p_gdn > 0
    pool_st_sds = (
        (
            sds(tuple(int(d) for d in ex.gdn_pool.conv[0].shape), ex.gdn_pool.conv[0].dtype, sharding=ex.gdn_pool.conv[0].sharding),
            sds(tuple(int(d) for d in ex.gdn_pool.rec[0].shape), ex.gdn_pool.rec[0].dtype, sharding=ex.gdn_pool.rec[0].sharding),
            sds(tuple(int(d) for d in ex.gdn_pool.conv_hist[0].shape), ex.gdn_pool.conv_hist[0].dtype, sharding=ex.gdn_pool.conv_hist[0].sharding),
            sds(tuple(int(d) for d in ex.gdn_pool.rec_hist[0].shape), ex.gdn_pool.rec_hist[0].dtype, sharding=ex.gdn_pool.rec_hist[0].sharding),
        )
        if use_pool
        else None
    )
    s2_jobs: List[layer_compile.StagePrecompileJob] = []
    s2_keys: Set[Any] = {j.key for j in s1_jobs}
    for bb in valid_b:
        gdn_st_sds = pool_st_sds if pool_st_sds is not None else (sds((bb, cdim, km1), jnp.float32, sharding=c_sh), sds((bb, nvl, dk, dv), jnp.float32, sharding=r_sh))
        has_g_sds = sds((bb,), jnp.bool_, sharding=(tok_sh if use_pool else ex._rep_dec))
        pool_meta_sds: Tuple[Any, ...] = (sds((bb,), jnp.int32, sharding=tok_sh), sds((bb,), jnp.int32, sharding=tok_sh)) if use_pool else ()
        for q_v in (1, *verify_qs):
            ek, _ = s1_meta[(bb, q_v)]
            h_info, cos_info, sin_info = _compiled_out_sds(jax, s1_built[ek])
            meta_base: Tuple[Any, ...] = (
                (cos_info, sin_info, sds((bb,), jnp.int32, sharding=tok_sh), sds((bb, dec_pps), jnp.int32, sharding=bt_sh), has_g_sds, *pool_meta_sds)
                if has_full
                else (cos_info, sin_info, None, None, has_g_sds, *pool_meta_sds)
            )
            meta_sds = (*meta_base, sds((dp_s * (bb // dp_s + 1),), jnp.int32, sharding=cu_sh)) if q_v > 1 else meta_base
            for g in ex._layer_groups:
                grp_w = tuple(layers_d[li] for li in g.layer_indices)
                grp_st_sds = tuple((gdn_st_sds if ex._gdn_idx[li] >= 0 else kv_sds[ex._full_idx[li]]) for li in g.layer_indices)
                gk, gfn = ex._get_group_fn(g.sig, is_prefill=False, tb=bb, pps=dec_pps, sample_weights=grp_w, q_len=q_v, use_gdn_pool=use_pool)
                if gk not in s2_keys:
                    s2_keys.add(gk)
                    s2_jobs.append(layer_compile.StagePrecompileJob(gk, gfn, (h_info, grp_st_sds, grp_w, meta_sds)))
            for epn in ((False, True) if q_v > 1 else (False,)):
                fk, ffn = ex._get_final_fn(is_prefill=False, tb=bb * q_v, compute_logits=False, emit_pre_norm=epn)
                if fk not in s2_keys:
                    s2_keys.add(fk)
                    s2_jobs.append(layer_compile.StagePrecompileJob(fk, ffn, (h_info, fw_d), aot_split=layer_compile.StageAotSplit((h_info,), fw_d, ())))
    ex._layer_exec.precompile_stage_jobs(s2_jobs, label="qwen35_decode:groups", workers=eff_w, use_exec_disk_cache=use_disk_cache)

    ready_vals: List[Any] = []
    for bb in valid_b:
        if use_pool:
            c_list, r_list = [], []
            has_g = jax.device_put(np.zeros((bb,), np.bool_), tok_sh)
            pool_meta_t: Tuple[Any, ...] = (jax.device_put(np.full((bb,), -1, np.int32), tok_sh), jax.device_put(np.full((bb,), -1, np.int32), tok_sh))
        else:
            c_list, r_list, has_g = _prepare_per_layer_gdn_in(None, bb, ex._p_gdn, (), ex.cfg, ex.tp_size, mesh, jax, jnp, dp_ax=dax)
            pool_meta_t = ()
        entry = jax.device_put(jnp.zeros((bb, ex.cfg.hidden_size), jnp.bfloat16) if se else jnp.zeros((bb,), jnp.int32), bt_sh if se else tok_sh)
        rp_d = jax.device_put(jnp.zeros((bb,), jnp.int32), tok_sh) if has_full else None
        if has_full:
            bt_w, sl_d = np.full((bb, dec_pps), -1, np.int32), np.zeros((bb,), np.int32)
            bt_w[0, 0], sl_d[0] = 0, 1
            meta_tail: Tuple[Any, ...] = (jax.device_put(jnp.asarray(sl_d, jnp.int32), tok_sh), jax.device_put(jnp.asarray(bt_w, jnp.int32), bt_sh), has_g, *pool_meta_t)
        else:
            meta_tail = (None, None, has_g, *pool_meta_t)
        dec_out = ex._run_groups_and_final(is_prefill=False, tb=bb, pps=dec_pps, se=se, cmp_lg=False, emit_pn=False, entry=entry, pos_a=rp_d, meta_tail=meta_tail, c_list=c_list, r_list=r_list, wv=wv_d, use_gdn_pool=use_pool)
        ready_vals.extend(prewarm_gdn_state_helpers(bb, ex._p_gdn, ex.cfg, ex.tp_size, mesh, jax, jnp, dp_ax=dax, block=False))
        ready_vals.append(jax.device_put(jax.device_put(np.zeros((bb,), np.int32), ex.primary_device), tok_sh))
        if dp_s > 1 and dec_out[0] is not None:
            gfn = _cached_gather_bucket_fn(jax, tuple(int(d) for d in dec_out[0].shape), dec_out[0].dtype, ex._rep_dec, ix_len=bb, in_sh=dec_out[0].sharding)
            ready_vals.append(gfn(dec_out[0], jax.device_put(np.zeros((bb,), np.int32), ex._rep_dec)))
        for q_v in verify_qs:
            tb_v, b_loc = bb * q_v, bb // dp_s
            ent_v = jax.device_put(jnp.zeros((tb_v, ex.cfg.hidden_size), jnp.bfloat16) if se else jnp.zeros((tb_v,), jnp.int32), bt_sh if se else tok_sh)
            rp_v = jax.device_put(jnp.zeros((tb_v,), jnp.int32), tok_sh) if has_full else None
            ready_vals.append(jax.device_put(jax.device_put(np.zeros((tb_v,), np.int32), ex.primary_device), tok_sh))
            cu_np = np.zeros((dp_s * (b_loc + 1),), np.int32)
            cu_np[1 : b_loc + 1] = q_v
            mt_v = (*meta_tail, jax.device_put(cu_np, cu_sh))
            for epn in (False, True):
                v_out = ex._run_groups_and_final(is_prefill=False, tb=bb, pps=dec_pps, se=se, cmp_lg=False, emit_pn=epn, entry=ent_v, pos_a=rp_v, meta_tail=mt_v, c_list=c_list, r_list=r_list, wv=wv_d, q_len=q_v, use_gdn_pool=use_pool)
                ready_vals.extend(x for x in v_out if x is not None)
                if v_out[0] is not None:
                    gfn_v = _cached_gather_bucket_fn(jax, tuple(int(d) for d in v_out[0].shape), v_out[0].dtype, ex._rep_dec, ix_len=tb_v, in_sh=v_out[0].sharding)
                    ready_vals.append(gfn_v(v_out[0], jax.device_put(np.zeros((tb_v,), np.int32), ex._rep_dec)))
                if epn and v_out[1] is not None:
                    gfn_p = _cached_gather_bucket_fn(jax, tuple(int(d) for d in v_out[1].shape), v_out[1].dtype, ex._rep_dec, ix_len=tb_v, in_sh=v_out[1].sharding)
                    ready_vals.append(gfn_p(v_out[1], jax.device_put(np.zeros((tb_v,), np.int32), ex._rep_dec)))
        ready_vals.extend(x for x in (*dec_out, *c_list, *r_list) if x is not None)
        if bb not in ex.warmed_decode_buckets:
            ex.warmed_decode_buckets.append(bb)
    if ex._p_gdn > 0 and valid_b and ex.gdn_pool is None:
        out_sh_c = rt_mesh.make_sharding(mesh, (None, tp_ax, None))
        out_sh_r = rt_mesh.make_sharding(mesh, (None, tp_ax, None, None))
        c_dst_map = {b: _cached_zero_fn(jax, jnp, (b, cdim, km1), jnp.float32, c_sh)() for b in valid_b}
        r_dst_map = {b: _cached_zero_fn(jax, jnp, (b, nvl, dk, dv), jnp.float32, r_sh)() for b in valid_b}
        ix_map = {b: jax.device_put(np.zeros((b,), np.int32), ex._rep_dec) for b in valid_b}
        keep_map = {b: jax.device_put(np.ones((b,), np.bool_), ex._rep_dec) for b in valid_b}
        c_rep_z_sh = rt_mesh.make_sharding(mesh, (dax,)) if (dax and not tp_ax) else None
        for b_src in sorted({1, *valid_b}):
            c_s = c_dst_map[b_src] if b_src in c_dst_map else None
            r_s = r_dst_map[b_src] if b_src in r_dst_map else None
            c_can = jax.jit(lambda x: x, out_shardings=c_rep_z_sh)(c_s) if (c_s is not None and c_rep_z_sh is not None) else None
            r_can = jax.jit(lambda x: x, out_shardings=c_rep_z_sh)(r_s) if (r_s is not None and c_rep_z_sh is not None) else None
            c_rep = jax.device_put(np.zeros((b_src, cdim, km1), np.float32), ex._rep_dec)
            r_rep = jax.device_put(np.zeros((b_src, nvl, dk, dv), np.float32), ex._rep_dec)
            for b_dst in valid_b:
                ix_d, keep_d, c_d_z, r_d_z = ix_map[b_dst], keep_map[b_dst], c_dst_map[b_dst], r_dst_map[b_dst]
                if b_src == 1:
                    c_1o = _cached_zero_fn(jax, jnp, (1, cdim, km1), jnp.float32, out_sh_c)()
                    r_1o = _cached_zero_fn(jax, jnp, (1, nvl, dk, dv), jnp.float32, out_sh_r)()
                    for s_sh, c_in, r_in in ((out_sh_c, c_1o, r_1o), (ex._rep_dec, c_rep, r_rep)):
                        s_shr = out_sh_r if s_sh == out_sh_c else ex._rep_dec
                        ready_vals.append(_cached_gather_to_bucket_fn(jax, jnp, (1, cdim, km1), (b_dst, cdim, km1), jnp.float32, c_sh, s_sh)(c_in, ix_d, keep_d))
                        ready_vals.append(_cached_gather_to_bucket_fn(jax, jnp, (1, nvl, dk, dv), (b_dst, nvl, dk, dv), jnp.float32, r_sh, s_shr)(r_in, ix_d, keep_d))
                        ready_vals.append(_cached_gather_merge_fn(jax, jnp, (1, cdim, km1), (b_dst, cdim, km1), jnp.float32, c_sh, s_sh)(c_d_z, c_in, ix_d, keep_d))
                        ready_vals.append(_cached_gather_merge_fn(jax, jnp, (1, nvl, dk, dv), (b_dst, nvl, dk, dv), jnp.float32, r_sh, s_shr)(r_d_z, r_in, ix_d, keep_d))
                if c_s is not None and b_dst < b_src:
                    ready_vals.append(_cached_gather_bucket_fn(jax, (b_src, cdim, km1), jnp.float32, out_sh_c, ix_len=b_dst, in_sh=c_sh)(c_s, ix_d))
                    ready_vals.append(_cached_gather_bucket_fn(jax, (b_src, nvl, dk, dv), jnp.float32, out_sh_r, ix_len=b_dst, in_sh=r_sh)(r_s, ix_d))
                if c_s is not None and b_dst != b_src:
                    c_pairs = [(c_sh, c_s), (ex._rep_dec, c_rep)] + ([(c_rep_z_sh, c_can)] if c_can is not None else [])
                    r_pairs = [(r_sh, r_s), (ex._rep_dec, r_rep)] + ([(c_rep_z_sh, r_can)] if r_can is not None else [])
                    for s_sh, c_in in c_pairs:
                        ready_vals.append(_cached_gather_to_bucket_fn(jax, jnp, (b_src, cdim, km1), (b_dst, cdim, km1), jnp.float32, c_sh, s_sh)(c_in, ix_d, keep_d))
                        ready_vals.append(_cached_gather_merge_fn(jax, jnp, (b_src, cdim, km1), (b_dst, cdim, km1), jnp.float32, c_sh, s_sh)(c_d_z, c_in, ix_d, keep_d))
                    for s_sh, r_in in r_pairs:
                        ready_vals.append(_cached_gather_to_bucket_fn(jax, jnp, (b_src, nvl, dk, dv), (b_dst, nvl, dk, dv), jnp.float32, r_sh, s_sh)(r_in, ix_d, keep_d))
                        ready_vals.append(_cached_gather_merge_fn(jax, jnp, (b_src, nvl, dk, dv), (b_dst, nvl, dk, dv), jnp.float32, r_sh, s_sh)(r_d_z, r_in, ix_d, keep_d))
    ready_vals.extend(x for x in ex.kv.layers if x is not None)
    if ready_vals:
        jax.block_until_ready(ready_vals)
    return valid_b, len(s2_keys)


def _warm_prefill_branch(
    ex: Any, prefill_buckets: Sequence[int], warmup_plan: Optional[PrefillWarmupPlan], *,
    pre_pps: int, se: bool, eff_w: int, use_disk_cache: bool, jax: Any, jnp: Any, np: Any,
) -> Tuple[Tuple[int, ...], int]:
    sds = jax.ShapeDtypeStruct
    cp_s, mesh_p = max(1, int(ex.mode_cfg.prefill_cp_size)), ex.w.prefill_mesh
    tax_p = "cp" if ("cp" in mesh_p.axis_names and cp_s > 1) else None
    tok_sh_p = rt_mesh.make_sharding(mesh_p, (tax_p, None) if tax_p else ())
    pos_sh_p = rt_mesh.make_sharding(mesh_p, (tax_p,) if tax_p else ())
    mpos_sh_p = rt_mesh.make_sharding(mesh_p, (None, tax_p) if tax_p else ())
    nsl = int(ex._s_max)
    wv_p, _ = ex.w.stable_view(is_prefill=True, stage_entry=se, compute_logits=False)
    emb_p, layers_p, fw_p, _, _ = wv_p
    plan = warmup_plan or PrefillWarmupPlan(
        buckets=tuple(int(t) for t in prefill_buckets),
        capture_aux_modes=(False, True) if ex._warmup_capture_aux else (False,),
        last_only_modes=(False, True),
        has_mm_modes=(False,),
        aot_repeat=2 if ex._aot is not None else 1,
    )
    aot_rep = max(1, int(plan.aot_repeat))
    bks = tuple(dict.fromkeys((-(-int(raw_tb) // cp_s)) * cp_s for raw_tb in plan.buckets))
    if not bks:
        return (), 0

    tp_ax_p = "tp" if ("tp" in mesh_p.axis_names and ex.tp_size > 1) else None
    c_sh_p, r_sh_p = rt_mesh.make_sharding(mesh_p, (None, tp_ax_p, None)), rt_mesh.make_sharding(mesh_p, (None, tp_ax_p, None, None))
    cdim, km1 = ex.cfg.gdn_conv_dim, max(0, ex.cfg.linear_conv_kernel_dim - 1)
    nvl, dk, dv = ex.cfg.linear_num_value_heads, ex.cfg.linear_key_head_dim, ex.cfg.linear_value_head_dim
    c_sds_p, r_sds_p = sds((nsl, cdim, km1), jnp.float32, sharding=c_sh_p), sds((nsl, nvl, dk, dv), jnp.float32, sharding=r_sh_p)
    pre_kv_sh = rt_mesh.make_sharding(mesh_p, tuple(ex.kv.prefill_spec))
    kv_sds_p = [sds(tuple(int(d) for d in ex.kv.layer_for_mesh(fi, is_prefill=True).shape), ex.kv.layers[fi].dtype, sharding=pre_kv_sh) for fi in range(ex._p_full)]
    has_full = ex._p_full > 0
    s1_jobs: List[layer_compile.StagePrecompileJob] = []
    s1_meta: Dict[int, Tuple[Any, Any, Any, Any, Any]] = {}
    for tb in bks:
        desc = PrefillBucketWarmupDesc(tb, pre_pps, se, nsl, cp_s, ex.tap_slots_for_bucket(tb))
        ek, efn = ex._get_embed_fn(is_prefill=True, tb=desc.tb, stage_entry=desc.stage_entry)
        ent_sds = sds((desc.tb, ex.cfg.hidden_size), jnp.bfloat16, sharding=tok_sh_p) if se else sds((desc.tb,), jnp.int32, sharding=pos_sh_p)
        pos_sds = sds((3, desc.tb), jnp.int32, sharding=mpos_sh_p) if has_full else None
        mm_emb_p, mm_mask_p = (None, None) if se else ex.zero_mm_buffers(desc.tb, tok_sh_p, pos_sh_p)
        head = (ent_sds, pos_sds) if se else (ent_sds, pos_sds, mm_emb_p, mm_mask_p)
        s1_meta[desc.tb] = (ek, desc, pos_sds, mm_emb_p, mm_mask_p)
        s1_jobs.append(layer_compile.StagePrecompileJob(ek, efn, head + (emb_p,), aot_split=layer_compile.StageAotSplit(head, emb_p, ())))
    s1_built = ex._layer_exec.precompile_stage_jobs(s1_jobs, label="qwen35_prefill:embed", workers=eff_w, use_exec_disk_cache=use_disk_cache)

    sl_sds, cu_sds = sds((nsl,), jnp.int32, sharding=ex._rep_pre), sds((nsl + 1,), jnp.int32, sharding=ex._rep_pre)
    bt_sds, ow_sds = sds((nsl, pre_pps), jnp.int32, sharding=ex._rep_pre), sds((nsl,), jnp.int32, sharding=ex._rep_pre)
    has_g_sds, last_idx_sds = sds((nsl,), jnp.bool_, sharding=ex._rep_pre), sds((nsl,), jnp.int32, sharding=ex._rep_pre)
    nr_s, n_dec_s = jnp.int32(1), jnp.int32(0)

    s2_jobs: List[layer_compile.StagePrecompileJob] = []
    s2_keys: Set[Any] = {j.key for j in s1_jobs}
    for tb in bks:
        ek, desc, _, _, _ = s1_meta[tb]
        h_info, cos_info, sin_info = _compiled_out_sds(jax, s1_built[ek])
        val_sds, st_sds, sid_sds = sds((tb,), jnp.bool_, sharding=pos_sh_p), sds((tb,), jnp.bool_, sharding=pos_sh_p), sds((tb,), jnp.int32, sharding=pos_sh_p)
        tap_extra = (sds((tb,), jnp.int32, sharding=pos_sh_p),) if desc.tap_slots > 0 else ()
        meta_sds = (cos_info, sin_info, sl_sds, cu_sds, bt_sds, val_sds, st_sds, sid_sds, ow_sds, nr_s, n_dec_s, has_g_sds, *tap_extra)
        for g in ex._layer_groups:
            grp_w = tuple(layers_p[li] for li in g.layer_indices)
            grp_st_sds = tuple(((c_sds_p, r_sds_p) if ex._gdn_idx[li] >= 0 else kv_sds_p[ex._full_idx[li]]) for li in g.layer_indices)
            gk, gfn = ex._get_group_fn(g.sig, is_prefill=True, tb=tb, pps=pre_pps, sample_weights=grp_w)
            if gk not in s2_keys:
                s2_keys.add(gk)
                s2_jobs.append(layer_compile.StagePrecompileJob(gk, gfn, (h_info, grp_st_sds, grp_w, meta_sds)))
        for emit_pn in plan.capture_aux_modes:
            epn = bool(emit_pn)
            ex._record_bucket_key(True, ("pre", tb, pre_pps, se, False, epn))
            fk, ffn = ex._get_final_fn(is_prefill=True, tb=tb, compute_logits=False, emit_pre_norm=epn)
            if fk not in s2_keys:
                s2_keys.add(fk)
                s2_jobs.append(layer_compile.StagePrecompileJob(fk, ffn, (h_info, last_idx_sds, fw_p), aot_split=layer_compile.StageAotSplit((h_info, last_idx_sds), fw_p, ())))
    ex._layer_exec.precompile_stage_jobs(s2_jobs, label="qwen35_prefill:groups", workers=eff_w, use_exec_disk_cache=use_disk_cache)
    for tb in bks:
        for emit_pn in plan.capture_aux_modes:
            fk = ("prefill", "final_norm", tb, False, bool(emit_pn), ex.stage.is_last_stage)
            if fk in ex._layer_exec._compiled:
                for out_sds in jax.tree_util.tree_leaves(_compiled_out_sds(jax, ex._layer_exec._compiled[fk])):
                    if "shape" in dir(out_sds) and len(out_sds.shape) == 2:
                        prewarm_mixed_gather_for_sds(jax, out_sds, axis=0)
        if has_full:
            prewarm_mixed_gather_for_sds(jax, sds((3, tb), jnp.int32, sharding=mpos_sh_p), axis=1)

    ready_vals: List[Any] = [
        jax.device_put(jnp.asarray(np.zeros((nsl,), np.int32)), ex._rep_pre),
        jax.device_put(jnp.asarray(np.zeros((nsl + 1,), np.int32)), ex._rep_pre),
        jax.device_put(jnp.asarray(np.zeros((nsl, pre_pps), np.int32)), ex._rep_pre),
    ]
    last_idx_p = ready_vals[0]
    for tb in bks:
        ek, _, _, mm_emb_p, mm_mask_p = s1_meta[tb]
        if se:
            ent_p = jax.device_put(jnp.asarray(np.zeros((tb, ex.cfg.hidden_size), np.float32), jnp.bfloat16), tok_sh_p)
        else:
            ent_p = jax.device_put(jax.device_put(np.zeros((tb,), np.int32), ex.primary_device), pos_sh_p)
        pos_p = jax.device_put(jnp.asarray(np.zeros((3, tb), np.int32), jnp.int32), mpos_sh_p) if has_full else None
        val_p = jax.device_put(jnp.asarray(np.zeros((tb,), np.bool_)), pos_sh_p)
        sid_p = jax.device_put(jnp.asarray(np.zeros((tb,), np.int32)), pos_sh_p)
        ready_vals.extend(v for v in (ent_p, pos_p, val_p, sid_p) if v is not None)
        if ex._aot is not None:
            for _ in range(aot_rep):
                if not se:
                    x_a, _, _ = ex._layer_exec.call_executable(ek, (ent_p, pos_p, mm_emb_p, mm_mask_p, emb_p), aot_head=(ent_p, pos_p, mm_emb_p, mm_mask_p), aot_stable=emb_p, aot_tail=())
                else:
                    x_a, _, _ = ex._layer_exec.call_executable(ek, (ent_p, pos_p, emb_p), aot_head=(ent_p, pos_p), aot_stable=emb_p, aot_tail=())
                for emit_pn in plan.capture_aux_modes:
                    fk, _ = ex._get_final_fn(is_prefill=True, tb=tb, compute_logits=False, emit_pre_norm=bool(emit_pn))
                    fin_out = ex._layer_exec.call_executable(fk, (x_a, last_idx_p, fw_p), aot_head=(x_a, last_idx_p), aot_stable=fw_p, aot_tail=())
                    ready_vals.extend(v for v in fin_out if v is not None)
    for tb in bks:
        if tb not in ex.warmed_prefill_buckets:
            ex.warmed_prefill_buckets.append(tb)
    ready_vals.extend(prewarm_gdn_state_helpers(nsl, ex._p_gdn, ex.cfg, ex.tp_size, mesh_p, jax, jnp, block=False))
    if ex._p_gdn > 0:
        c_lp, r_lp, _ = _prepare_per_layer_gdn_in(None, nsl, ex._p_gdn, (), ex.cfg, ex.tp_size, mesh_p, jax, jnp)
        ext_out = extract_gdn_single_row(StackedGdnStates(1, ex._p_gdn, tuple(c_lp), tuple(r_lp), ex._p_gdn, (0,), 1), 0, ex._p_gdn)
        ready_vals.extend(x for x in (*ext_out.conv, *ext_out.recurrent) if x is not None)
    if ready_vals:
        jax.block_until_ready(ready_vals)
    return bks, len(s2_keys)


def run_qwen35_precompile_plan(
    ex: Any,
    prefill_buckets: Sequence[int],
    decode_buckets: Sequence[int],
    *,
    pps: Optional[int] = None,
    warmup_plan: Optional[PrefillWarmupPlan] = None,
    workers: int = 0,
) -> Qwen35WarmupResult:
    """Parallel, deduplicated warmup across decode and prefill buckets preserving 100% of Z0-Z4 keys."""
    import numpy as np

    ex._prefill_guard_armed = False
    se = not ex.stage.is_first_stage
    dec_pps = int(ex.pages_per_seq if pps is None else pps)
    pre_pps = int(ex.prefill_contract.p_max)
    can_dec = (
        ex._pd_role != "prefill"
        and bool(decode_buckets)
        and not (ex.mode_cfg.decode_mode == "single" and ex.mode_cfg.prefill_mode != "single")
    )
    can_pre = (
        (ex._pd_role != "decode" or ("_warmup_capture_aux" in dir(ex) and bool(ex._warmup_capture_aux)))
        and bool(prefill_buckets)
        and not (ex.mode_cfg.prefill_mode == "single" and ex.mode_cfg.decode_mode != "single")
    )
    jax, _, jnp = w_sb.require_worker_jax()
    eff_w = _eff_workers(workers)
    use_disk_cache = str(jax.default_backend()) != "cpu"
    dec_b: Tuple[int, ...] = ()
    dec_keys = 0
    if can_dec:
        dec_b, dec_keys = _warm_decode_branch(
            ex, decode_buckets, dec_pps=dec_pps, se=se, eff_w=eff_w, use_disk_cache=use_disk_cache, jax=jax, jnp=jnp, np=np
        )
    pre_b: Tuple[int, ...] = ()
    pre_keys = 0
    if can_pre:
        pre_b, pre_keys = _warm_prefill_branch(
            ex, prefill_buckets, warmup_plan, pre_pps=pre_pps, se=se, eff_w=eff_w, use_disk_cache=use_disk_cache, jax=jax, jnp=jnp, np=np
        )
    if can_dec or can_pre:
        for fi in range(ex._p_full):
            ex.kv.replace_layer(fi, rt_mesh.zero_array_preserving_sharding(ex.kv.layers[fi]))
        if ex._p_full > 0:
            jax.block_until_ready(list(ex.kv.layers))
    if can_pre and ex.prefill_contract.assert_no_runtime_compile:
        ex._prefill_guard_armed = True
    return Qwen35WarmupResult(
        prefill_buckets=pre_b,
        decode_buckets=dec_b,
        prefill_stage_keys=pre_keys,
        decode_stage_keys=dec_keys,
        aot_registered=len(ex._aot._plans) if ex._aot is not None else 0,
    )
