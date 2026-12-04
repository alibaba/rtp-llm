# -*- coding: utf-8 -*-
"""DeepSeek V4.1 SPMD per-layer compiled execution and TP20 JIT bucket runtime."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rtp_llm.tpu.worker.core.prefill_contract import PrefillContractSpec, PrefillWarmupPlan, ZeroRecompileGuard, build_prefill_contract_spec
from rtp_llm.tpu.worker.modules.base import linear, norms as base_norms, rope
from rtp_llm.tpu.worker.modules.hybrid.hyper_conn import mhc_collapse
from rtp_llm.tpu.worker.runtime import aot_compile as aot, async_chain as achain, batch_meta as bm, compile_cache as cc, layer_compile as lcomp, spmd_mesh as sp
from rtp_llm.tpu.worker.weights import quant_bind as qbind, spec_bind as sbind

from .config import (
    DEFAULT_DECODE_BUCKETS, DEFAULT_PREFILL_Q_BUCKETS, DEFAULT_PREFILL_S_MAX,
    Dsv41CompStepWeights, Dsv41GlobalLayerWeights, Dsv41HostLayer, Dsv41ModelParams, Dsv41SliceConfig, Dsv41ZeroBufCache,
    _mval, compute_p_max,
)
from .dsa_paged_attn import decode_produce_compressed_kv, decode_select_topk, select_paged_topk_prefill, write_global_kv_and_csa_first
from .dp_pages import pack_dp_rank_slots, resolve_decode_bucket_tokens, resolve_dsv41_dp_ranks
from .spmd_plan import (
    Dsv41SpmdPlan, Dsv41SpmdPools, _dsv41_phase_axes, _layer_spec_tree, _spmd_layer_step,
    build_dsv41_spmd_plan, init_spmd_pools, shard_stage_weights,
)


@dataclass(frozen=True)
class Dsv41StepPrep:
    x: Any
    pos: Any
    val: Any
    bt: Any
    owner_dp: Any
    carry: Any
    mm_embeds: Any
    mm_mask: Any
    seq_ids: Any
    seq_start: Any
    kv_lens: Any
    prev_lens: Any
    lt_idx: Any
    n_tok: int
    n_seq: int
    t_pad: int
    last_only: bool
    image_mask: Any = None
    inv_perm: Any = None
    packed_idx: Any = None


@dataclass(frozen=True)
class Dsv41StepOutput:
    hidden: Any
    stage_carry: Any = None
    aux_hidden: Any = None


@dataclass(frozen=True)
class Dsv41DeviceStepResult:
    hidden_dev: Any
    carry_dev: Any
    aux_dev: Any
    prep: Dsv41StepPrep


@dataclass(frozen=True)
class Dsv41LayerGroupInfo:
    idx: int
    lid: int
    ratio: int
    ksrc: Optional[int]
    is_kv_src: bool
    uses_g: bool
    isrc: Optional[int]
    is_idx_src: bool
    cand_mode: str
    r2_i: Optional[int]
    r1_i: Optional[int]


def _pad0(arr: Any, pad: int) -> Any:
    import numpy as np

    return np.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1)) if pad else arr


def _reorder_rows(arr: Any, prep: Dsv41StepPrep) -> Any:
    if prep.last_only:
        return arr[: int(prep.n_seq)]
    n_tok, inv, pidx = int(prep.n_tok), prep.inv_perm, prep.packed_idx
    if inv is not None:
        return arr[inv][:n_tok]
    return arr[pidx] if pidx is not None else arr[:n_tok]


def _get_zero_bufs(
    plan: Dsv41SpmdPlan, phase: str, t_pad: int, params: Dsv41ModelParams,
    mesh: Any, row_ax: Optional[str], row_sz: int, p_max: int, bs: int, ratio: int, fmap_len: int,
) -> Dsv41ZeroBufCache:
    del row_sz
    pb = max(1, int(bs) // max(1, int(ratio)))
    n_cand_blk = max(1, (int(p_max) * pb + 7) // 8)
    key = (phase, int(t_pad), str(row_ax or ""), int(params.hidden_size), int(params.hc_mult), int(n_cand_blk), int(fmap_len))
    if key in plan.zero_buf_cache:
        return plan.zero_buf_cache[key]
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    hid, hc = int(params.hidden_size), int(params.hc_mult)
    carry_np = np.zeros((int(t_pad), hc), dtype=np.float32)
    carry_np[:, 0] = 1.0
    sh_r1 = (row_ax,) if row_ax else ()
    sh_r2 = (row_ax, None) if row_ax else ()
    mm_emb = sp.shard_array(np.zeros((int(t_pad), hid), dtype=np.float32), mesh, sh_r2)
    mm_mask = sp.shard_array(np.zeros((int(t_pad),), dtype=bool), mesh, sh_r1)
    zb = Dsv41ZeroBufCache(
        mm_emb=mm_emb,
        mm_mask=mm_mask,
        carry_default=sp.shard_array(carry_np, mesh, sh_r2),
        fmap_zero=sp.place_replicated(jax, np.zeros((max(1, int(fmap_len)),), dtype=np.int32), mesh, dtype=jnp.int32),
        cand_bm_true=sp.shard_array(np.ones((int(t_pad), n_cand_blk), dtype=bool), mesh, sh_r2),
    )
    plan.zero_buf_cache[key] = zb
    return zb


def _resolve_prefill_bounds(plan: Dsv41SpmdPlan, pools: Dsv41SpmdPools, s_max: Optional[int], p_max: Optional[int]) -> Tuple[int, int]:
    sm = int(s_max) if (s_max is not None and int(s_max) > 0) else max(1, int(plan.prefill_s_max))
    if p_max is not None and int(p_max) > 0:
        pm = int(p_max)
    elif int(plan.prefill_p_max) > 0:
        pm = int(plan.prefill_p_max)
    else:
        bs, ppr, kvr = int(pools.block_size), int(pools.blocks_per_rank), int(pools.kv_ranks)
        pm = compute_p_max(int(plan.max_model_len or (ppr * bs)), bs, kv_num_blocks=ppr * kvr)
    return sm, pm


def prepare_spmd_inputs(
    plan: Dsv41SpmdPlan, *, phase: str, params: Dsv41ModelParams,
    token_ids: Optional[Any] = None, hidden_in: Optional[Any] = None, stage_carry: Optional[Any] = None,
    positions: Any, valid_mask: Optional[Any] = None, block_tables: Optional[Any] = None,
    slot_indices: Optional[Any] = None, bucket_size: Optional[int] = None,
    is_first_stage: bool = True, has_mm_embeds: bool = False, has_prefix: bool = False,
    image_mask: Optional[Any] = None, cu_q: Optional[Sequence[int]] = None,
    seq_lens: Optional[Sequence[int]] = None, mm_embeds: Optional[Any] = None,
    mm_mask: Optional[Any] = None, s_max: Optional[int] = None, p_max: Optional[int] = None,
    last_only: bool = False, fmap_len: int = 1, strict_bucket: bool = False,
) -> Dsv41StepPrep:
    del has_prefix
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    pools = plan.spmd_pools
    assert pools is not None
    mc, pos_np = plan.mode_cfg, np.asarray(positions, dtype=np.int32).reshape(-1)
    n_tok, hc_mult, ppr, kv_ranks, bs = int(pos_np.shape[0]), int(params.hc_mult), int(pools.blocks_per_rank), int(pools.kv_ranks), int(pools.block_size)
    val_np = np.ones((n_tok,), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).reshape(-1)
    if phase == "prefill":
        mesh, cp_sz, hid = plan.prefill_mesh, int(mc.prefill_cp_size), int(params.hidden_size)
        row_ax = "cp" if cp_sz > 1 else None
        sm, pm = _resolve_prefill_bounds(plan, pools, s_max, p_max)
        if bucket_size is None and plan.prefill_q_buckets:
            align = math.lcm(max(1, cp_sz), max(1, int(mc.prefill_tp_size)))
            t_tgt = bm.pick_bucket(max(1, n_tok), plan.prefill_q_buckets, align=align, label="prefill_tokens")
        else:
            t_tgt = max(int(bucket_size or max(1, n_tok)), max(1, n_tok))
        t_pad = (sp.cp_pad_len(t_tgt, cp_sz) if (t_tgt % (2 * cp_sz) == 0 or bucket_size is None) else ((t_tgt + cp_sz - 1) // cp_sz) * cp_sz) if cp_sz > 1 else t_tgt
        if strict_bucket and bucket_size is not None and int(t_pad) != int(bucket_size):
            raise ValueError(f"{phase} padded batch size t_pad={t_pad} != selected bucket_size={bucket_size}")
        cu = [int(x) for x in cu_q] if cu_q is not None else [0, n_tok]
        n_seq = max(1, len(cu) - 1)
        if n_seq > sm:
            raise ValueError(f"Packed prefill batch n_seq={n_seq} exceeds s_max={sm}")
        prev_s = [int(seq_lens[s]) for s in range(n_seq)] if seq_lens is not None else [int(pos_np[cu[s]]) if (cu[s] < cu[s + 1] and cu[s] < n_tok) else 0 for s in range(n_seq)]
        seq_ids_np, seq_start_np, q_len_s = np.zeros((n_tok,), dtype=np.int32), np.zeros((n_tok,), dtype=bool), []
        for s in range(n_seq):
            lo, hi = cu[s], cu[s + 1]
            q_len_s.append(max(0, hi - lo))
            if hi > lo:
                seq_ids_np[lo:hi] = s
                seq_start_np[lo] = True
        del slot_indices
        bt_arr = np.full((sm, pm), -1, dtype=np.int32)
        total_cap = max(1, ppr) * max(1, kv_ranks)
        if block_tables is not None:
            bta = np.asarray(block_tables, dtype=np.int32)
            if bta.ndim == 1:
                bta = bta[None, :]
            bt_rows: List[Sequence[int]] = []
            for s in range(n_seq):
                row_b = bta[s] if s < bta.shape[0] else bta[0]
                if len(row_b) > pm and any(int(b) >= 0 for b in row_b[pm:]):
                    raise achain.PreEnqueueError(f"prefill seq={s} block_table has active blocks beyond limit={pm} (row_len={len(row_b)})")
                bt_rows.append(row_b)
                for j in range(min(pm, len(row_b))):
                    if (b := int(row_b[j])) >= 0:
                        if b >= total_cap:
                            raise achain.PreEnqueueError(f"prefill seq={s} block_id {b} exceeds spmd capacity {total_cap}")
                        bt_arr[s, j] = b
            owner_s = resolve_dsv41_dp_ranks(bt_rows, prev_s, q_len_s, bs, kv_ranks, ppr) if kv_ranks > 1 else [0] * n_seq
        else:
            owner_s = [0] * n_seq
            for s in range(n_seq):
                for j in range(min(pm, ppr)):
                    bt_arr[s, j] = j
        owner_arr = np.zeros((sm,), dtype=np.int32)
        for s in range(n_seq):
            owner_arr[s] = owner_s[s]
        kv_lens_arr, prev_lens_arr = np.zeros((sm,), dtype=np.int32), np.zeros((sm,), dtype=np.int32)
        for s in range(n_seq):
            prev_lens_arr[s] = prev_s[s]
            kv_lens_arr[s] = prev_s[s] + q_len_s[s]
        pad = t_pad - n_tok
        zbuf = _get_zero_bufs(plan, "prefill", t_pad, params, mesh, row_ax, cp_sz, pm, bs, 2, fmap_len)
        pos_p, val_p = _pad0(pos_np, pad), _pad0(val_np, pad)
        seq_p, st_p = _pad0(seq_ids_np, pad), _pad0(seq_start_np, pad)
        img_p = _pad0(np.zeros((n_tok,), dtype=bool) if image_mask is None else np.asarray(image_mask, dtype=bool).reshape(-1), pad)
        if is_first_stage:
            tok_raw = np.zeros((n_tok,), dtype=np.int32) if token_ids is None else np.asarray(token_ids, dtype=np.int32).reshape(-1)
            x_p = _pad0(np.maximum(tok_raw, 0), pad)
        else:
            x_p = _pad0(np.asarray(hidden_in, np.float32), pad)
        use_mm_custom = bool(is_first_stage and (mm_embeds is not None or (has_mm_embeds and hidden_in is not None)))
        if use_mm_custom:
            mm_e_src = np.asarray(mm_embeds if mm_embeds is not None else hidden_in, dtype=np.float32)
            mm_m_src = np.asarray(mm_mask, dtype=bool).reshape(-1) if mm_mask is not None else val_np
            mm_e_p, mm_m_p = _pad0(mm_e_src, pad), _pad0(mm_m_src, pad)
        else:
            mm_e_p = mm_m_p = None
        c_p = _pad0(np.asarray(stage_carry, np.float32), pad) if (not is_first_stage and stage_carry is not None) else None
        perm = sp.cp_zigzag_perm(t_pad, cp_sz) if (cp_sz > 1 and t_pad % (2 * cp_sz) == 0) else None
        inv_perm = sp.cp_inv_perm(perm) if perm is not None else None
        if perm is not None:
            x_p, pos_p, val_p, seq_p, st_p, img_p = x_p[perm], pos_p[perm], val_p[perm], seq_p[perm], st_p[perm], img_p[perm]
            if mm_e_p is not None and mm_m_p is not None:
                mm_e_p, mm_m_p = mm_e_p[perm], mm_m_p[perm]
            if c_p is not None:
                c_p = c_p[perm]
        lt_idx_arr = np.full((sm,), -1, dtype=np.int32)
        for s in range(n_seq):
            if cu[s + 1] > cu[s]:
                orig_i = cu[s + 1] - 1
                lt_idx_arr[s] = inv_perm[orig_i] if inv_perm is not None else orig_i
        sh1_spec, sh2_spec = (row_ax,) if row_ax else (), (row_ax, None) if row_ax else ()
        return Dsv41StepPrep(
            x=sp.shard_array(x_p, mesh, sh1_spec if is_first_stage else sh2_spec),
            pos=sp.shard_array(pos_p, mesh, sh1_spec),
            val=sp.shard_array(val_p, mesh, sh1_spec),
            bt=sp.place_replicated(jax, bt_arr, mesh, dtype=jnp.int32),
            owner_dp=sp.place_replicated(jax, owner_arr, mesh, dtype=jnp.int32),
            carry=(sp.shard_array(c_p, mesh, sh2_spec) if c_p is not None else zbuf.carry_default),
            mm_embeds=(sp.shard_array(mm_e_p, mesh, sh2_spec) if mm_e_p is not None else zbuf.mm_emb),
            mm_mask=(sp.shard_array(mm_m_p, mesh, sh1_spec) if mm_m_p is not None else zbuf.mm_mask),
            seq_ids=sp.shard_array(seq_p, mesh, sh1_spec),
            seq_start=sp.shard_array(st_p, mesh, sh1_spec),
            kv_lens=sp.place_replicated(jax, kv_lens_arr, mesh, dtype=jnp.int32),
            prev_lens=sp.place_replicated(jax, prev_lens_arr, mesh, dtype=jnp.int32),
            lt_idx=sp.place_replicated(jax, lt_idx_arr, mesh, dtype=jnp.int32),
            n_tok=n_tok,
            n_seq=n_seq,
            t_pad=t_pad,
            last_only=bool(last_only),
            image_mask=sp.shard_array(img_p, mesh, sh1_spec),
            inv_perm=inv_perm,
        )

    mesh, dp_sz = plan.decode_mesh, max(1, int(mc.decode_dp_size))
    row_ax = "dp" if dp_sz > 1 else None
    bt_2d = np.tile(np.arange(ppr, dtype=np.int32)[None, :], (n_tok, 1)) if block_tables is None else np.asarray(block_tables, dtype=np.int32)
    bt_2d = bt_2d[None, :] if bt_2d.ndim == 1 else bt_2d
    dec_seq_lens = [int(seq_lens[i]) for i in range(n_tok)] if seq_lens is not None else [int(pos_np[i]) for i in range(n_tok)]
    ranks = resolve_dsv41_dp_ranks([bt_2d[i] for i in range(n_tok)], dec_seq_lens, [1] * n_tok, bs, kv_ranks, ppr) if block_tables is not None else [0] * n_tok
    rloc, b_pr, b_pad = pack_dp_rank_slots(ranks, dp_sz, int(bucket_size or n_tok))
    if strict_bucket and bucket_size is not None and int(b_pad) != int(bucket_size):
        raise achain.PreEnqueueError(f"{phase} padded batch size t_pad={b_pad} != selected bucket_size={bucket_size}")
    zbuf = _get_zero_bufs(plan, "decode", b_pad, params, mesh, row_ax, dp_sz, ppr, bs, 2, fmap_len)
    use_mm_dec = bool(is_first_stage and (mm_embeds is not None or (has_mm_embeds and hidden_in is not None)))
    x_src = np.asarray(hidden_in, np.float32) if (not is_first_stage) else (np.zeros((n_tok,), np.int32) if token_ids is None else np.maximum(np.asarray(token_ids, np.int32).reshape(-1), 0))
    c_src = None if stage_carry is None else np.asarray(stage_carry, np.float32)
    x_p = np.zeros((b_pad, int(x_src.shape[-1])) if (not is_first_stage) else (b_pad,), dtype=x_src.dtype)
    pos_p, val_p, bt_p, pidx = np.zeros((b_pad,), np.int32), np.zeros((b_pad,), bool), np.zeros((b_pad, ppr), np.int32), np.zeros((n_tok,), np.int32)
    c_p = np.zeros((b_pad, hc_mult), np.float32) if c_src is not None else None
    mm_e_src = np.asarray(mm_embeds if mm_embeds is not None else hidden_in, np.float32) if use_mm_dec else None
    mm_m_src = (np.asarray(mm_mask, dtype=bool).reshape(-1) if mm_mask is not None else val_np) if use_mm_dec else None
    mm_e_p = np.zeros((b_pad, int(params.hidden_size)), np.float32) if use_mm_dec else None
    mm_m_p = np.zeros((b_pad,), dtype=bool) if use_mm_dec else None
    total_cap = max(1, ppr) * max(1, kv_ranks)
    for i, (r, lr) in enumerate(rloc):
        dst = r * b_pr + lr
        pidx[i], pos_p[dst], val_p[dst], x_p[dst] = dst, pos_np[i], bool(val_np[i]), x_src[i]
        if c_p is not None and c_src is not None:
            c_p[dst] = c_src[i]
        if mm_e_p is not None and mm_e_src is not None and mm_m_p is not None and mm_m_src is not None:
            mm_e_p[dst], mm_m_p[dst] = mm_e_src[i], bool(mm_m_src[i])
        row_b = bt_2d[i]
        act_end = max(0, (dec_seq_lens[i] + bs) // bs)
        if act_end > ppr or (len(row_b) > ppr and any(int(b) >= 0 for b in row_b[ppr:act_end])):
            raise achain.PreEnqueueError(f"decode seq={i} block_table has active blocks beyond limit={ppr} (row_len={len(row_b)})")
        for j, b_raw in enumerate(row_b[:ppr]):
            if (b := int(b_raw)) >= 0:
                if b >= total_cap:
                    raise achain.PreEnqueueError(f"decode seq={i} block_id {b} exceeds spmd capacity {total_cap}")
                bt_p[dst, j] = (b % ppr) if kv_ranks > 1 else b
    sh1_spec, sh2_spec = (row_ax,) if row_ax else (), (row_ax, None) if row_ax else ()
    mm_e_d = sp.shard_array(mm_e_p, mesh, sh2_spec) if mm_e_p is not None else zbuf.mm_emb
    mm_m_d = sp.shard_array(mm_m_p, mesh, sh1_spec) if mm_m_p is not None else zbuf.mm_mask
    return Dsv41StepPrep(
        x=sp.shard_array(x_p, mesh, sh1_spec if is_first_stage else sh2_spec),
        pos=sp.shard_array(pos_p, mesh, sh1_spec),
        val=sp.shard_array(val_p, mesh, sh1_spec),
        bt=sp.shard_array(bt_p, mesh, sh2_spec),
        owner_dp=sp.place_replicated(jax, np.int32(0), mesh, dtype=jnp.int32),
        carry=(sp.shard_array(c_p, mesh, sh2_spec) if c_p is not None else zbuf.carry_default),
        mm_embeds=mm_e_d,
        mm_mask=mm_m_d,
        seq_ids=sp.shard_array(np.zeros((b_pad,), dtype=np.int32), mesh, sh1_spec),
        seq_start=sp.shard_array(np.ones((b_pad,), dtype=bool), mesh, sh1_spec),
        kv_lens=sp.shard_array(pos_p + 1, mesh, sh1_spec),
        prev_lens=sp.shard_array(pos_p, mesh, sh1_spec),
        lt_idx=sp.place_replicated(jax, np.arange(b_pad, dtype=np.int32), mesh, dtype=jnp.int32),
        n_tok=n_tok,
        n_seq=n_tok,
        t_pad=b_pad,
        last_only=False,
        packed_idx=pidx,
    )


def unpack_spmd_outputs(out_h: Any, carry_out: Any, aux_out: Any, prep: Dsv41StepPrep, *, has_aux: bool, is_last_stage: bool) -> Dsv41StepOutput:
    import numpy as np

    jax, _, _ = sbind.require_worker_jax()
    h_np = sp.to_host_np(jax, out_h, dtype=np.float32)
    h_out = h_np[: int(prep.n_seq)] if (prep.last_only and not has_aux) else _reorder_rows(h_np, prep)
    c_out = _reorder_rows(sp.to_host_np(jax, carry_out, dtype=np.float32), prep) if (not is_last_stage and carry_out is not None) else None
    a_out = _reorder_rows(sp.to_host_np(jax, aux_out, dtype=np.float32), prep) if (has_aux and aux_out is not None) else None
    return Dsv41StepOutput(hidden=h_out, stage_carry=c_out, aux_hidden=a_out)


def _swap_pools_mesh(plan: Dsv41SpmdPlan, kp: Any, vp: Any, gp: Tuple[Any, ...], to_prefill: bool) -> Tuple[Any, Any, Tuple[Any, ...]]:
    mc = plan.mode_cfg
    if not (mc.kv_layout == "page_sharded" and int(mc.decode_dp_size) > 1):
        return kp, vp, gp
    mesh = plan.prefill_mesh if to_prefill else plan.decode_mesh
    ax = ("cp" if int(mc.prefill_cp_size) > 1 else ("tp" if int(mc.prefill_tp_size) > 1 else None)) if to_prefill else "dp"
    kvr = 1 if plan.spmd_pools is None else int(plan.spmd_pools.kv_ranks)
    if ax is not None and int(mesh.shape[ax]) != kvr:
        raise sp.ParallelConfigError(f"dsv41 _swap_pools_mesh axis {ax!r} size {int(mesh.shape[ax])} != kv_ranks={kvr}")
    ps = (ax, None, None, None) if ax else ()
    alias = lambda lst: [sp.zero_copy_mesh_alias(a, mesh, ps) for a in lst]
    return alias(kp), alias(vp), tuple(alias(g) for g in gp)


def _dsv41_layer_meta(plan: Dsv41SpmdPlan, phase: str) -> Tuple[Tuple[lcomp.LayerGroupSpec, ...], List[Dsv41LayerGroupInfo]]:
    gm = plan.global_meta
    has_comp = bool(gm is not None and gm.has_comp)
    layers = plan.prefill_layers if phase == "prefill" else plan.decode_layers
    gw_map = (gm.prefill if phase == "prefill" else gm.decode) if (gm is not None and has_comp) else {}
    r2_i = {int(l): i for i, l in enumerate(gm.r2_comp_lids)} if (gm is not None and has_comp) else {}
    r1_i = {int(l): i for i, l in enumerate(gm.r1_comp_lids)} if (gm is not None and has_comp) else {}
    sigs, infos = [], []
    for idx_l, lid in enumerate(plan.layer_ids):
        lw, gw_l = layers[idx_l], gw_map.get(lid)
        ratio = int(gm.ratio_map.get(lid, 0)) if (gm is not None and has_comp) else 0
        ksrc = gm.kv_src_map.get(lid) if (gm is not None and has_comp and ratio > 0) else None
        is_kv_src = bool(has_comp and ratio > 0 and ksrc == lid and gw_l is not None and gw_l.compressor is not None)
        uses_g = bool(has_comp and ratio > 0 and ksrc is not None and (ksrc in r2_i or ksrc in r1_i))
        isrc = gm.idx_src_map.get(lid) if (gm is not None and uses_g) else None
        is_idx_src = bool(uses_g and isrc == lid and gw_l is not None and gw_l.indexer is not None and gw_l.indexer.wq_b is not None)
        cand_mode = ("publish" if lid == gm.cand_src_lid else ("restricted" if lid > gm.cand_src_lid else "plain")) if (gm is not None and is_idx_src) else ("shared" if (uses_g and isrc is not None) else "none")
        sigs.append((ratio, is_kv_src, uses_g, is_idx_src, cand_mode, lw.ffn.gate_bias_vl is not None, lw.attn.sink is not None))
        infos.append(Dsv41LayerGroupInfo(
            idx=idx_l, lid=int(lid), ratio=ratio, ksrc=ksrc, is_kv_src=is_kv_src,
            uses_g=uses_g, isrc=isrc, is_idx_src=is_idx_src, cand_mode=cand_mode,
            r2_i=r2_i.get(ksrc) if ksrc is not None else None,
            r1_i=r1_i.get(ksrc) if ksrc is not None else None,
        ))
    return lcomp.plan_layer_groups(tuple(sigs), max_cycle_period=1), infos


def run_spmd_stage_step(
    plan: Dsv41SpmdPlan, *, phase: str, params: Dsv41ModelParams,
    token_ids: Optional[Any] = None, hidden_in: Optional[Any] = None, stage_carry: Optional[Any] = None,
    positions: Any, valid_mask: Optional[Any] = None, block_tables: Optional[Any] = None,
    slot_indices: Optional[Any] = None, is_first_stage: bool = True, is_last_stage: bool = True,
    has_mm_embeds: bool = False, has_prefix: bool = False, capture_layer_ids: Sequence[int] = (),
    future_map: Any = None, image_mask: Optional[Any] = None,
    jit_cache: Optional[Dict[Any, Callable[..., Any]]] = None, aot_disp: Optional[aot.AotDispatcher] = None,
    bucket_size: Optional[int] = None, compile_counter: Optional[Callable[[], None]] = None,
    return_device: bool = False, cu_q: Optional[Sequence[int]] = None,
    seq_lens: Optional[Sequence[int]] = None, mm_embeds: Optional[Any] = None,
    mm_mask: Optional[Any] = None, s_max: Optional[int] = None, p_max: Optional[int] = None,
    last_only: bool = False, strict_bucket: bool = False,
) -> Union[Dsv41StepOutput, Dsv41DeviceStepResult]:
    del has_prefix
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    if future_map is not None and phase == "decode":
        plan.decode_fmap_len = max(1, int(future_map.shape[0]))
    fmap_len = plan.decode_fmap_len if phase == "decode" else 1
    prep = prepare_spmd_inputs(
        plan, phase=phase, params=params, token_ids=token_ids, hidden_in=hidden_in, stage_carry=stage_carry,
        positions=positions, valid_mask=valid_mask, block_tables=block_tables, slot_indices=slot_indices,
        bucket_size=bucket_size, is_first_stage=is_first_stage, has_mm_embeds=has_mm_embeds,
        image_mask=image_mask, cu_q=cu_q, seq_lens=seq_lens, mm_embeds=mm_embeds, mm_mask=mm_mask,
        s_max=s_max, p_max=p_max, last_only=last_only, fmap_len=fmap_len, strict_bucket=strict_bucket,
    )
    if strict_bucket and bucket_size is not None and int(prep.t_pad) != int(bucket_size):
        raise ValueError(f"{phase} padded batch size t_pad={prep.t_pad} != selected bucket_size={bucket_size}")
    mc = plan.mode_cfg
    mesh, is_pre, cp_sz, _, tp_sz, cp_ax, tp_ax, ep_on, ep_ax, row_ax, pool_ax, pool_sp = _dsv41_phase_axes(plan, phase)
    gm, has_comp = plan.global_meta, bool(plan.global_meta is not None and plan.global_meta.has_comp)
    stage_lids, cap_t, t_pad = list(plan.layer_ids), tuple(int(i) for i in capture_layer_ids), int(prep.t_pad)
    lid_to_pos = {int(l): i for i, l in enumerate(stage_lids)}
    cap_positions = tuple(lid_to_pos[i] for i in cap_t if i in lid_to_pos)
    hc_mult, hid, eps = int(params.hc_mult), int(params.hidden_size), float(params.rms_norm_eps)
    r1, r2, r3 = (P(row_ax) if row_ax else P()), (P(row_ax, None) if row_ax else P()), (P(row_ax, None, None) if row_ax else P())
    bt_sp = P() if is_pre else (P(row_ax, None) if row_ax else P())
    if plan.layer_exec is None:
        plan.layer_exec = lcomp.CompiledLayerExecutor(jax=jax, aot_dispatcher=aot_disp, label="dsv41")
    elif aot_disp is not None and plan.layer_exec.aot is None:
        plan.layer_exec.aot = aot_disp
    lex, rep = plan.layer_exec, sp.make_sharding(mesh, ())
    pools = plan.spmd_pools
    assert pools is not None
    kp, vp, gp = _swap_pools_mesh(plan, pools.k, pools.v, tuple(pools.global_pools or ()), to_prefill=is_pre)
    gp_mut = [list(g) for g in gp] if has_comp else []
    emb_d = (sp.zero_copy_mesh_alias(plan.embed, mesh, ()) if phase == "decode" else plan.embed) if plan.embed is not None else jax.device_put(jnp.zeros((1, hid), jnp.float32), rep)
    fn_d = (sp.zero_copy_mesh_alias(plan.final_norm, mesh, ()) if phase == "prefill" else plan.final_norm) if plan.final_norm is not None else jax.device_put(jnp.ones((hid,), jnp.float32), rep)
    ring_size = cp_sz if (is_pre and pool_ax == "cp") else (tp_sz if (is_pre and pool_ax == "tp") else 1)
    sm, pm = _resolve_prefill_bounds(plan, pools, s_max, p_max)
    zbuf = _get_zero_bufs(plan, phase, t_pad, params, mesh, row_ax, cp_sz if is_pre else 1, pm, int(pools.block_size), 2, fmap_len)
    fmap_in = sp.zero_copy_mesh_alias(future_map, mesh, ()) if (future_map is not None and is_first_stage and phase == "decode") else zbuf.fmap_zero

    def _wrap_smap(body: Callable[..., Any], in_sp: Tuple[Any, ...], out_sp: Any) -> Callable[..., Any]:
        def _call(*args: Any) -> Any:
            if compile_counter is not None:
                compile_counter()
            return sp.shard_map_compat(jax, body, mesh=mesh, in_specs=in_sp, out_specs=out_sp)(*args)

        return _call

    emb_key = ("embed", phase, t_pad, is_first_stage, has_comp)

    def _build_emb() -> Callable[..., Any]:
        in_sp = (r1 if is_first_stage else r2, r1, r1, r2, r2 if is_first_stage else P(), r1 if is_first_stage else P(), P(), P())
        out_sp = (r3, r2, r2, r2, r2, r2) if has_comp else (r3, r2, r2, r2)

        def _eb(x_l: Any, pos_l: Any, _val_l: Any, c_l: Any, mm_l: Any, mm_m: Any, fmap_l: Any, emb_l: Any) -> Tuple[Any, ...]:
            on_tpu = str(jax.default_backend()) == "tpu"
            if is_first_stage:
                tk = achain.resolve_future_token_ids(x_l, fmap_l)
                tok_e = emb_l[jnp.clip(tk, 0, int(emb_l.shape[0]) - 1)]
                tok_e = tok_e.astype(jnp.bfloat16) if on_tpu else tok_e
                emb_r = jnp.where(mm_m[:, None], mm_l.astype(tok_e.dtype), tok_e)
                res = jnp.broadcast_to(emb_r[:, None, :], (emb_r.shape[0], hc_mult, hid))
                prev_m = jnp.zeros((emb_r.shape[0], hc_mult), jnp.float32).at[:, 0].set(jnp.float32(1.0))
            else:
                xr = x_l.astype(jnp.bfloat16) if on_tpu else x_l
                res = xr.reshape(xr.shape[0], hc_mult, hid) if (xr.ndim == 2 and int(xr.shape[-1]) == hc_mult * hid) else xr
                prev_m = c_l
            cos0, sin0 = rope.rope_cos_sin(pos_l, int(params.qk_rope_head_dim), float(params.rope_theta), jnp=jnp)
            if not has_comp:
                return res, prev_m, cos0, sin0
            rd, b_c, orig = int(params.qk_rope_head_dim), float(params.compress_rope_theta or 160000.0), int(params.rope_original_max_pos or 0)
            cos1, sin1 = rope.yarn_rope_cos_sin(pos_l, rd, theta=b_c, factor=float(params.rope_factor or 16.0), original_seq_len=orig, beta_fast=float(params.rope_beta_fast or 32), beta_slow=float(params.rope_beta_slow or 1), jnp=jnp) if orig > 0 else rope.rope_cos_sin(pos_l, rd, b_c, jnp=jnp)
            return res, prev_m, cos0, sin0, cos1, sin1

        return _wrap_smap(_eb, in_sp, out_sp)

    emb_head = (prep.x, prep.pos, prep.val, prep.carry, prep.mm_embeds, prep.mm_mask, fmap_in)
    lex.get_or_build(emb_key, _build_emb)
    emb_out = lex.call_executable(emb_key, (*emb_head, emb_d), aot_head=emb_head, aot_stable=emb_d, aot_tail=())
    res, prev_m, cos0, sin0 = emb_out[:4]
    cos1, sin1 = emb_out[4:] if has_comp else (cos0, sin0)
    layers_w = plan.prefill_layers if is_pre else plan.decode_layers
    groups, infos = _dsv41_layer_meta(plan, phase)
    bkey_base = (t_pad,)
    if not has_comp:
        sh_args = (prep.pos, prep.val, prep.bt, cos0, sin0, prep.seq_ids, prep.kv_lens, prep.image_mask) if is_pre else (prep.pos, prep.val, prep.bt, cos0, sin0)
        sh_sp = (r1, r1, bt_sp, r2, r2, r1, P(), r1) if is_pre else (r1, r1, bt_sp, r2, r2)

        def _build_swa_grp(grp: lcomp.LayerGroupSpec) -> Callable[..., Any]:
            idx0 = grp.layer_indices[0]
            lw_sp = _layer_spec_tree(layers_w[idx0], tp_ax=tp_ax, ep_ax=ep_ax, tp_sz=tp_sz, ep_on=ep_on, o_groups=int(params.o_groups))

            def _lb(h_c: Tuple[Any, Any], st: Tuple[Any, Any], lw_l: Any, *sa: Any) -> Tuple[Tuple[Any, Any], Tuple[Any, Any]]:
                pos_l, val_l, bt_l, c0, s0 = sa[:5]
                seq_l, kv_l, img_l = (sa[5], sa[6], sa[7]) if is_pre else (None, None, None)
                nr, npm, nkl, nvl = _spmd_layer_step(h_c[0], h_c[1], lw_l, st[0], st[1], pos_l, val_l, bt_l, cos_sin=(c0, s0), params=params, mc=mc, phase=phase, cp_ax=cp_ax, tp_ax=tp_ax, ep_ax=ep_ax, comb_gated=bool(plan.mhc_comb_gated), router_topk=plan.router_topk, image_mask=img_l, seq_id_l=seq_l, kv_lens=kv_l, pool_ax=pool_ax, ring_size=ring_size)
                return (nr, npm), (nkl, nvl)

            return _wrap_smap(_lb, ((r3, r2), (pool_sp, pool_sp), lw_sp, *sh_sp), ((r3, r2), (pool_sp, pool_sp)))

        (res, prev_m), aux_out = lex.run_groups(
            (res, prev_m), groups, phase=f"layer_{phase}", bucket_key=bkey_base,
            get_group_weights=lambda g: layers_w[g.layer_indices[0]],
            get_group_state=lambda g: (kp[g.layer_indices[0]], vp[g.layer_indices[0]]),
            set_group_state=lambda g, st: (kp.__setitem__(g.layer_indices[0], st[0]), vp.__setitem__(g.layer_indices[0], st[1])) and None,
            build_group_fn=_build_swa_grp, shared_args=sh_args, donate_argnums=(1,), aux_layers=cap_positions,
        )
    else:
        assert gm is not None
        gw_map, aux_out, g_cache, tk_cache = (gm.prefill if is_pre else gm.decode), {}, {}, {}
        tk_sp = P(row_ax, None) if row_ax else P()
        g_sp_dec = P(row_ax, None, None) if row_ax else P()
        cand_bm_cur: Any = zbuf.cand_bm_true
        cand_bm_ratio: int = 2

        def _decode_gather_ctx(g_p: Any, i_p: Any, bt_l: Any) -> Tuple[Any, Any]:
            return g_p[0, bt_l].reshape(int(bt_l.shape[0]), -1, int(params.head_dim)), i_p[0, bt_l].reshape(int(bt_l.shape[0]), -1, int(params.indexer_head_dim))

        for grp in groups:
            idx = grp.layer_indices[0]
            info = infos[idx]
            lid, ratio, ksrc, is_kv_src, uses_g, isrc, is_idx_src, cand_mode = info.lid, info.ratio, info.ksrc, info.is_kv_src, info.uses_g, info.isrc, info.is_idx_src, info.cand_mode
            if (not is_pre) and uses_g and not is_kv_src and ksrc is not None and ksrc not in g_cache:
                pg, pi, li = (0, 2, info.r2_i) if info.r2_i is not None else (1, 3, info.r1_i)
                assert li is not None
                g_cache[ksrc] = lex.run_stage(("decode_gather_ctx", phase, t_pad, ratio), lambda: _wrap_smap(_decode_gather_ctx, (pool_sp, pool_sp, bt_sp), (g_sp_dec, g_sp_dec)), (gp_mut[pg][li], gp_mut[pi][li], prep.bt))
            lw_i, gw_l = layers_w[idx], (gw_map.get(lid) or Dsv41GlobalLayerWeights())
            w_in: Any = (lw_i, gw_l) if (is_kv_src or is_idx_src) else lw_i
            if is_kv_src and ratio == 2:
                li = info.r2_i
                assert li is not None
                st_in: Tuple[Any, ...] = (kp[idx], vp[idx], gp_mut[0][li], gp_mut[2][li], gp_mut[4][li])
            elif is_kv_src and ratio == 1:
                li = info.r1_i
                assert li is not None
                st_in = (kp[idx], vp[idx], gp_mut[1][li], gp_mut[3][li])
            else:
                st_in = (kp[idx], vp[idx])
            extra_c: List[Any] = []
            extra_sp: List[Any] = []
            if is_pre:
                if uses_g and not is_kv_src and ksrc is not None:
                    pg, pi, li_s = (0, 2, info.r2_i) if info.r2_i is not None else (1, 3, info.r1_i)
                    assert li_s is not None
                    extra_c.append(gp_mut[pg][li_s])
                    extra_sp.append(pool_sp)
                    if is_idx_src:
                        extra_c.append(gp_mut[pi][li_s])
                        extra_sp.append(pool_sp)
                if is_idx_src and cand_mode == "restricted":
                    extra_c.append(cand_bm_cur)
                    extra_sp.append(tk_sp)
                if uses_g and not is_idx_src and isrc is not None:
                    extra_c.extend(tk_cache[isrc])
                    extra_sp.extend([tk_sp, tk_sp])
                sh_c = (prep.pos, prep.val, prep.bt, cos0, sin0, cos1, sin1, prep.seq_ids, prep.seq_start, prep.kv_lens, prep.prev_lens, prep.image_mask) + tuple(extra_c)
                sh_sp_c = (r1, r1, bt_sp, r2, r2, r2, r2, r1, r1, P(), P(), r1) + tuple(extra_sp)
            else:
                if uses_g and not is_kv_src and ksrc is not None:
                    extra_c.extend(g_cache[ksrc])
                    extra_sp.extend([g_sp_dec, g_sp_dec])
                if is_idx_src and cand_mode == "restricted":
                    extra_c.append(cand_bm_cur)
                    extra_sp.append(tk_sp)
                if uses_g and not is_idx_src and isrc is not None:
                    extra_c.extend(tk_cache[isrc])
                    extra_sp.extend([tk_sp, tk_sp])
                sh_c = (prep.pos, prep.val, prep.bt, cos0, sin0, cos1, sin1) + tuple(extra_c)
                sh_sp_c = (r1, r1, bt_sp, r2, r2, r2, r2) + tuple(extra_sp)
            lkey = (f"layer_{phase}", grp.sig, t_pad)

            def _build_comp_grp(
                *,
                _lw_i: Any = lw_i,
                _gw_l: Any = gw_l,
                _st_in: Tuple[Any, ...] = st_in,
                _sh_sp_c: Tuple[Any, ...] = sh_sp_c,
                _is_kv_src: bool = is_kv_src,
                _uses_g: bool = uses_g,
                _is_idx_src: bool = is_idx_src,
                _cand_mode: str = cand_mode,
                _ratio: int = ratio,
                _ksrc: Optional[int] = ksrc,
                _isrc: Optional[int] = isrc,
                _cand_bm_ratio: int = cand_bm_ratio,
            ) -> Callable[..., Any]:
                lw_sp = _layer_spec_tree(_lw_i, tp_ax=tp_ax, ep_ax=ep_ax, tp_sz=tp_sz, ep_on=ep_on, o_groups=int(params.o_groups))
                w_sp_i: Any = (lw_sp, jax.tree_util.tree_map(lambda x: None if x is None else P(), _gw_l, is_leaf=lambda x: x is None)) if (_is_kv_src or _is_idx_src) else lw_sp
                st_sp = (pool_sp,) * len(_st_in)

                def _cb(h_c: Tuple[Any, Any], st: Tuple[Any, ...], wi: Any, *sa: Any) -> Tuple[Any, ...]:
                    r_in, pm_in = h_c
                    lw_l, gwl = wi if (_is_kv_src or _is_idx_src) else (wi, Dsv41GlobalLayerWeights())
                    if is_pre:
                        pos_l, val_l, bt_l, c0, s0, c1, s1, seq_l, st_l, kv_l, prev_l, img_l = sa[:12]
                        ci = 12
                    else:
                        pos_l, val_l, bt_l, c0, s0, c1, s1 = sa[:7]
                        seq_l = st_l = kv_l = prev_l = img_l = None
                        ci = 7
                    g_pool_l = i_pool_l = g_ctx = i_ctx = None
                    if is_pre and _uses_g and not _is_kv_src and _ksrc is not None:
                        g_pool_l = sa[ci]
                        ci += 1
                        if _is_idx_src:
                            i_pool_l = sa[ci]
                            ci += 1
                    elif (not is_pre) and _uses_g and not _is_kv_src and _ksrc is not None:
                        g_ctx, i_ctx = sa[ci], sa[ci + 1]
                        ci += 2
                    cb_in = sa[ci] if (_is_idx_src and _cand_mode == "restricted") else None
                    ci += int(_is_idx_src and _cand_mode == "restricted")
                    tk_i, tk_v = (sa[ci], sa[ci + 1]) if (_uses_g and not _is_idx_src and _isrc is not None) else (None, None)
                    hp, st_out = None, list(st)
                    if _is_kv_src:
                        comp, idx_w = gwl.compressor, gwl.indexer
                        assert comp is not None and idx_w is not None
                        cd = Dsv41CompStepWeights(wkv=comp.wkv, norm=comp.norm, wk=idx_w.wk, k_norm=idx_w.k_norm, wgate=comp.wgate)
                        hp = base_norms.rms_norm(mhc_collapse(r_in, pm_in), lw_l.norms.attn_norm, eps=eps, cast_before_scale=True)
                        if is_pre:
                            gn, in_, cn = write_global_kv_and_csa_first(hp, cd, st[2], st[3], st[4] if _ratio == 2 else st[2], pos_l, val_l, seq_l, st_l, bt_l, prev_l, ratio=_ratio, params=params, cp_ax=cp_ax, cp_sz=cp_sz, pool_ax=pool_ax, ring_size=ring_size)
                            st_out[2], st_out[3] = gn, in_
                            if _ratio == 2:
                                st_out[4] = cn
                            g_pool_l, i_pool_l = gn, in_
                        else:
                            gn, in_, cn = decode_produce_compressed_kv(hp, cd, st[2], st[3], st[4] if _ratio == 2 else st[2], pos_l, val_l, bt_l, ratio=_ratio, params=params)
                            st_out[2], st_out[3] = gn, in_
                            if _ratio == 2:
                                st_out[4] = cn
                            g_ctx, i_ctx = _decode_gather_ctx(gn, in_, bt_l)
                    pub_o = None
                    if _is_idx_src:
                        hp = hp if hp is not None else base_norms.rms_norm(mhc_collapse(r_in, pm_in), lw_l.norms.attn_norm, eps=eps, cast_before_scale=True)
                        qai = base_norms.rms_norm(linear.fast_linear_tpu(hp, lw_l.attn.wq_a, lw_l.attn.wq_a_scale), lw_l.attn.q_norm, eps=eps, cast_before_scale=True)
                        assert gwl.indexer is not None
                        if is_pre:
                            assert i_pool_l is not None
                            tk_i, tk_v, pub_o = select_paged_topk_prefill(hp, qai, gwl.indexer, i_pool_l, c1, s1, pos_l, val_l, seq_l, bt_l, kv_l, ratio=_ratio, params=params, pool_ax=pool_ax, ring_size=ring_size, cand_mode=_cand_mode, cand_bitmap=cb_in, cand_ratio=_cand_bm_ratio)
                        else:
                            assert i_ctx is not None
                            tk_i, tk_v, pub_o = decode_select_topk(hp, qai, gwl.indexer, i_ctx, c1, s1, pos_l, val_l, ratio=_ratio, params=params, cand_mode=_cand_mode, cand_bitmap=cb_in, cand_ratio=_cand_bm_ratio)
                    nr, npm, st_out[0], st_out[1] = _spmd_layer_step(r_in, pm_in, lw_l, st_out[0], st_out[1], pos_l, val_l, bt_l, cos_sin=(c0, s0), params=params, mc=mc, phase=phase, cp_ax=cp_ax, tp_ax=tp_ax, ep_ax=ep_ax, comb_gated=bool(plan.mhc_comb_gated), router_topk=plan.router_topk, image_mask=img_l, seq_id_l=seq_l, kv_lens=kv_l, pool_ax=pool_ax, ring_size=ring_size, g_pool=g_pool_l, g_ctx=g_ctx, topk_idx=tk_i, topk_val=tk_v, ratio=_ratio)
                    meta_o: List[Any] = []
                    if (not is_pre) and _is_kv_src:
                        meta_o.extend([g_ctx, i_ctx])
                    if _is_idx_src:
                        meta_o.extend([tk_i, tk_v, pub_o])
                    return (nr, npm), tuple(st_out), tuple(meta_o)

                out_m: List[Any] = []
                if (not is_pre) and _is_kv_src:
                    out_m.extend([g_sp_dec, g_sp_dec])
                if _is_idx_src:
                    out_m.extend([tk_sp, tk_sp, tk_sp])
                return _wrap_smap(_cb, ((r3, r2), st_sp, w_sp_i, *_sh_sp_c), ((r3, r2), st_sp, tuple(out_m)))

            lex.get_or_build(lkey, _build_comp_grp, donate_argnums=(1,))
            (res, prev_m), st_new, meta_o = lex.call_executable(lkey, ((res, prev_m), st_in, w_in, *sh_c))
            kp[idx], vp[idx] = st_new[0], st_new[1]
            if is_kv_src and ratio == 2:
                li = info.r2_i
                assert li is not None
                gp_mut[0][li], gp_mut[2][li], gp_mut[4][li] = st_new[2], st_new[3], st_new[4]
            elif is_kv_src and ratio == 1:
                li = info.r1_i
                assert li is not None
                gp_mut[1][li], gp_mut[3][li] = st_new[2], st_new[3]
            mi = 0
            if (not is_pre) and is_kv_src:
                g_cache[lid] = (meta_o[0], meta_o[1])
                mi = 2
            if is_idx_src:
                tk_cache[lid] = (meta_o[mi], meta_o[mi + 1])
                if cand_mode == "publish":
                    cand_bm_cur, cand_bm_ratio = meta_o[mi + 2], ratio
            if idx in cap_positions:
                aux_out[idx] = (res, prev_m)

    has_aux = bool(cap_positions)
    use_last_dev = bool(prep.last_only and not has_aux)
    fn_key = ("final_norm", phase, t_pad, is_last_stage, len(cap_positions), use_last_dev)

    def _build_fn() -> Callable[..., Any]:
        in_sp = (r3, r2, P()) + (r3,) * len(cap_positions) + (P(),)
        out_sp_h = P() if use_last_dev else r2

        def _fb(r_in: Any, pm_in: Any, lt_idx_l: Any, *rest: Any) -> Tuple[Any, Any, Any]:
            caps_in, fn_l = rest[:-1], rest[-1]
            aux_o = jnp.concatenate([c.astype(jnp.float32).mean(axis=1).astype(c.dtype) for c in caps_in], axis=-1) if caps_in else jnp.zeros((r_in.shape[0], 1), jnp.float32)
            out_h, carry_o = (base_norms.rms_norm(mhc_collapse(r_in, pm_in), fn_l, eps=eps, cast_before_scale=True), jnp.zeros((r_in.shape[0], hc_mult), jnp.float32)) if is_last_stage else (r_in.reshape(r_in.shape[0], hc_mult * hid), pm_in)
            if use_last_dev:
                t_loc = int(out_h.shape[0])
                base = (lax.axis_index(row_ax).astype(jnp.int32) * jnp.int32(t_loc)) if row_ax is not None else jnp.int32(0)
                rel = lt_idx_l.astype(jnp.int32) - base
                on_r = (lt_idx_l >= 0) & (rel >= 0) & (rel < jnp.int32(t_loc))
                picked = jnp.where(on_r[:, None], out_h[jnp.clip(rel, 0, t_loc - 1)].astype(jnp.float32), jnp.float32(0.0))
                out_h = (lax.psum(picked, row_ax) if row_ax is not None else picked).astype(out_h.dtype)
            return out_h, carry_o, aux_o

        return _wrap_smap(_fb, in_sp, (out_sp_h, r2, r2))

    fn_head = (res, prev_m, prep.lt_idx) + tuple(aux_out[pos][0] for pos in cap_positions)
    lex.get_or_build(fn_key, _build_fn)
    out_h, carry_o, aux_o = lex.call_executable(fn_key, (*fn_head, fn_d), aot_head=fn_head, aot_stable=fn_d, aot_tail=())
    if jit_cache is not None:
        jit_cache[(phase, t_pad, is_first_stage, is_last_stage, len(cap_positions), use_last_dev)] = lex
    kp_n, vp_n, gp_n = _swap_pools_mesh(plan, kp, vp, tuple(gp_mut) if has_comp else (), to_prefill=False) if is_pre else (kp, vp, tuple(gp_mut) if has_comp else ())
    pools.k, pools.v = kp_n, vp_n
    if gp_n:
        pools.global_pools = gp_n  # type: ignore[assignment]
    if return_device:
        return Dsv41DeviceStepResult(hidden_dev=out_h, carry_dev=None if is_last_stage else carry_o, aux_dev=aux_o if has_aux else None, prep=prep)
    return unpack_spmd_outputs(out_h, carry_o, aux_o, prep, has_aux=has_aux, is_last_stage=is_last_stage)


@dataclass(frozen=True)
class Tp20JitConfig:
    enabled: bool = False
    decode_buckets: Tuple[int, ...] = DEFAULT_DECODE_BUCKETS
    prefill_token_buckets: Tuple[int, ...] = DEFAULT_PREFILL_Q_BUCKETS
    warmup_matrix: bool = False
    aot_dispatch: bool = False
    s_max: int = DEFAULT_PREFILL_S_MAX
    p_max: int = 0
    assert_no_runtime_compile: bool = False


def resolve_tp20_jit_config(cfg_map: Optional[Mapping[str, Any]]) -> Tp20JitConfig:
    m = cfg_map or {}
    return Tp20JitConfig(
        bool(m.get("tp20_jit_buckets") or m.get("enable_cuda_graph") or m.get("warmup_matrix")),
        tuple(bm.positive_buckets(m.get("decode_buckets") or DEFAULT_DECODE_BUCKETS, "decode_buckets")),
        tuple(bm.positive_buckets(m.get("prefill_token_buckets") or DEFAULT_PREFILL_Q_BUCKETS, "prefill_token_buckets")),
        bool(m.get("warmup_matrix", False)),
        bool(aot.aot_dispatch_enabled(m).value),
        max(1, int(m.get("prefill_s_max") or m.get("max_prefill_seqs") or DEFAULT_PREFILL_S_MAX)),
        max(0, int(m.get("prefill_p_max") or 0)),
        bool(m.get("assert_no_runtime_compile", False)),
    )


def ensure_stage_plan_for_tp20(cfg_map: Mapping[str, Any], *, layer_weights: Sequence[Union[Dsv41HostLayer, Mapping[str, Any]]], embed: Any, final_norm: Any, lm_head: Any = None, params: Dsv41ModelParams, num_blocks: int, block_size: int, slice_cfg: Optional[Dsv41SliceConfig] = None, moe_bind: Optional[Mapping[int, Union[qbind.MoeGmmBind, Mapping[str, Any]]]] = None) -> Dsv41SpmdPlan:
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
        self.warmup_done, self._assert_no_runtime_compile = False, bool(cfg.assert_no_runtime_compile)
        self.warmup_buckets: List[Tuple[str, int]] = []
        if plan.layer_exec is None:
            plan.layer_exec = lcomp.CompiledLayerExecutor(aot_dispatcher=self._aot, label="dsv41")
        elif self._aot is not None and plan.layer_exec.aot is None:
            plan.layer_exec.aot = self._aot
        self._layer_exec = plan.layer_exec
        pools = plan.spmd_pools
        bs = 16 if pools is None else int(pools.block_size)
        ppr = 4 if pools is None else int(pools.blocks_per_rank)
        kvr = 1 if pools is None else int(pools.kv_ranks)
        mc = plan.mode_cfg
        max_ml = int(cfg_map.get("max_model_len") or cfg_map.get("max_seq_len") or plan.max_model_len or (ppr * bs))
        self.contract: PrefillContractSpec = build_prefill_contract_spec(
            q_buckets=cfg.prefill_token_buckets, max_model_len=max_ml, page_size=bs,
            kv_num_blocks=ppr * kvr, s_max=cfg.s_max, cp_size=int(mc.prefill_cp_size),
            tp_size=int(mc.prefill_tp_size), assert_no_runtime_compile=bool(cfg.assert_no_runtime_compile),
        )
        if cfg.p_max > 0:
            self.contract = PrefillContractSpec(
                q_buckets=self.contract.q_buckets, q_chunk=self.contract.q_chunk, p_max=int(cfg.p_max),
                s_max=self.contract.s_max, page_size=self.contract.page_size, cp_size=self.contract.cp_size,
                tp_size=self.contract.tp_size, assert_no_runtime_compile=self.contract.assert_no_runtime_compile,
            )
        plan.prefill_q_buckets = self.contract.q_buckets
        plan.prefill_s_max = self.contract.s_max
        plan.prefill_p_max = self.contract.p_max
        self._compile_cache = cc.CompileCacheManager.from_runner_config(cfg_map, model_dir=str(cfg_map.get("model_path") or ""), buckets=list(cfg.decode_buckets), pages_per_seq=ppr, num_layers=len(plan.layer_ids), page_size=bs)
        self._compile_cache.setup()

    @property
    def layer_exec(self) -> lcomp.CompiledLayerExecutor:
        return self._layer_exec

    def _on_compile(self) -> None:
        self.compile_count += 1

    def arm_zero_recompile_guard(self, enabled: bool = True) -> None:
        self._assert_no_runtime_compile = bool(enabled)

    def warmup(self, future_map: Any = None, *, last_only_modes: Sequence[bool] = (False, True), arm_guard: bool = True) -> None:
        import numpy as np

        pools = self.plan.spmd_pools
        assert pools is not None
        hid, hc, ppr, sm = int(self.params.hidden_size), int(self.params.hc_mult), int(pools.blocks_per_rank), int(self.contract.s_max)
        wplan = PrefillWarmupPlan(
            buckets=self.cfg.prefill_token_buckets,
            capture_aux_modes=(True, False) if self.capture_layer_ids else (False,),
            last_only_modes=tuple(bool(x) for x in last_only_modes),
            aot_repeat=(2 if self._aot is not None else 1),
        )
        pre_opts: List[Tuple[Sequence[int], bool]] = [((), lo) for lo in wplan.last_only_modes]
        if self.capture_layer_ids:
            pre_opts.append((self.capture_layer_ids, False))
        for b in wplan.buckets:
            for caps, lo in pre_opts:
                for _ in range(wplan.aot_repeat):
                    run_spmd_stage_step(
                        self.plan, phase="prefill", params=self.params,
                        token_ids=np.zeros((b,), np.int32) if self.is_first_stage else None,
                        hidden_in=None if self.is_first_stage else np.zeros((b, hc * hid), np.float32),
                        stage_carry=None if self.is_first_stage else np.full((b, hc), 1.0 / hc, np.float32),
                        positions=np.arange(b, dtype=np.int32), valid_mask=np.zeros((b,), dtype=bool),
                        block_tables=np.zeros((sm, self.contract.p_max), np.int32),
                        slot_indices=np.arange(sm, dtype=np.int32),
                        is_first_stage=self.is_first_stage, is_last_stage=self.is_last_stage,
                        capture_layer_ids=caps, jit_cache=self._jit_cache, aot_disp=self._aot,
                        bucket_size=b, compile_counter=self._on_compile, s_max=sm, p_max=self.contract.p_max, last_only=lo,
                    )
            self.warmup_buckets.append(("prefill", int(b)))
        cap_opts = [self.capture_layer_ids, ()] if self.capture_layer_ids else [()]
        kvr = int(pools.kv_ranks)
        for b in self.cfg.decode_buckets:
            bt_w = np.repeat((np.arange(b, dtype=np.int32) % kvr)[:, None] * ppr, ppr, axis=1) if kvr > 1 else np.zeros((b, ppr), np.int32)
            for caps in cap_opts:
                run_spmd_stage_step(
                    self.plan, phase="decode", params=self.params,
                    token_ids=np.zeros((b,), np.int32) if self.is_first_stage else None,
                    hidden_in=None if self.is_first_stage else np.zeros((b, hc * hid), np.float32),
                    stage_carry=None if self.is_first_stage else np.full((b, hc), 1.0 / hc, np.float32),
                    positions=np.zeros((b,), np.int32), valid_mask=np.zeros((b,), dtype=bool),
                    block_tables=bt_w, slot_indices=np.arange(b, dtype=np.int32),
                    is_first_stage=self.is_first_stage, is_last_stage=self.is_last_stage,
                    capture_layer_ids=caps, future_map=(future_map if self.has_future_map else None),
                    jit_cache=self._jit_cache, aot_disp=self._aot, bucket_size=b, compile_counter=self._on_compile,
                )
            self.warmup_buckets.append(("decode", int(b)))
        pools.k = [sp.zero_array_preserving_sharding(a) for a in pools.k]
        pools.v = [sp.zero_array_preserving_sharding(a) for a in pools.v]
        if pools.global_pools is not None:
            pools.global_pools = tuple([sp.zero_array_preserving_sharding(a) for a in g] for g in pools.global_pools)  # type: ignore[assignment]
        self.warmup_done = True
        if arm_guard or self.cfg.assert_no_runtime_compile:
            self._assert_no_runtime_compile = True

    def run(
        self, *, phase: str, token_ids: Optional[Any], hidden_in: Optional[Any], stage_carry: Optional[Any],
        positions: Any, valid_mask: Optional[Any] = None, block_tables: Optional[Any] = None,
        slot_indices: Optional[Any] = None, has_mm_embeds: bool = False, has_prefix: bool = False,
        capture_aux: bool = False, future_map: Any = None, image_mask: Optional[Any] = None,
        return_device: bool = False, cu_q: Optional[Sequence[int]] = None, seq_lens: Optional[Sequence[int]] = None,
        mm_embeds: Optional[Any] = None, mm_mask: Optional[Any] = None, last_only: bool = False,
    ) -> Union[Dsv41StepOutput, Dsv41DeviceStepResult]:
        del has_prefix
        n = max(1, len(positions))
        mc = self.plan.mode_cfg
        if phase == "prefill":
            align = math.lcm(max(1, int(mc.prefill_cp_size)), max(1, int(mc.prefill_tp_size)))
            b_sz = self.contract.pick_bucket(n, align=align)
        else:
            b_sz = pick_step_bucket_size(
                phase,
                positions,
                slot_indices,
                mc,
                self.contract,
                self.cfg.decode_buckets,
                block_tables=block_tables,
                seq_lens=seq_lens,
                pools=self.plan.spmd_pools,
            )
        c0 = self.compile_count
        jax_mod = sbind.require_worker_jax()[0]

        def _invoke() -> Union[Dsv41StepOutput, Dsv41DeviceStepResult]:
            return run_spmd_stage_step(
                self.plan, phase=phase, params=self.params, token_ids=token_ids, hidden_in=hidden_in,
                stage_carry=stage_carry, positions=positions, valid_mask=valid_mask, block_tables=block_tables,
                slot_indices=slot_indices, is_first_stage=self.is_first_stage, is_last_stage=self.is_last_stage,
                has_mm_embeds=has_mm_embeds, capture_layer_ids=self.capture_layer_ids if capture_aux else (),
                future_map=future_map, image_mask=image_mask, jit_cache=self._jit_cache, aot_disp=self._aot,
                bucket_size=b_sz, compile_counter=self._on_compile, return_device=return_device,
                cu_q=cu_q, seq_lens=seq_lens, mm_embeds=mm_embeds, mm_mask=mm_mask,
                s_max=self.contract.s_max, p_max=self.contract.p_max, last_only=last_only, strict_bucket=True,
            )

        if self._assert_no_runtime_compile:
            with ZeroRecompileGuard(jax_mod, layer_exec=self._layer_exec, assert_no_runtime_compile=True, label=f"dsv41_{phase}_b{b_sz}"):
                out = _invoke()
        else:
            out = _invoke()
        if self.compile_count == c0:
            self.hit_count += 1
        return out

    def state(self) -> Dict[str, Any]:
        return {
            "enabled": True, "decode_buckets": list(self.cfg.decode_buckets), "prefill_token_buckets": list(self.cfg.prefill_token_buckets),
            "s_max": int(self.contract.s_max), "p_max": int(self.contract.p_max), "q_chunk": int(self.contract.q_chunk),
            "assert_no_runtime_compile": bool(self._assert_no_runtime_compile), "compile_count": self.compile_count,
            "hit_count": self.hit_count, "compiled_keys": len(self._layer_exec._jitted), "layer_compile": self._layer_exec.stats(),
            "warmup_done": self.warmup_done, "warmup_buckets": list(self.warmup_buckets), "aot_dispatch": self.cfg.aot_dispatch,
            "aot_stats": self._aot.stats() if self._aot is not None else None, "compile_cache": self._compile_cache.stats(),
        }


def resolve_direct_step_contract(plan: Dsv41SpmdPlan, cfg_map: Any, block_size: int) -> Tuple[PrefillContractSpec, Tuple[int, ...], cc.CompileCacheManager]:
    pools = plan.spmd_pools
    bs = int(block_size) if pools is None else int(pools.block_size)
    ppr = 4 if pools is None else int(pools.blocks_per_rank)
    kvr = 1 if pools is None else int(pools.kv_ranks)
    mc = plan.mode_cfg
    pre_b = tuple(bm.positive_buckets(_mval(cfg_map, "prefill_token_buckets") or plan.prefill_q_buckets or DEFAULT_PREFILL_Q_BUCKETS, "prefill_token_buckets"))
    dec_b = tuple(bm.positive_buckets(_mval(cfg_map, "decode_buckets") or DEFAULT_DECODE_BUCKETS, "decode_buckets"))
    s_max = max(1, int(_mval(cfg_map, "prefill_s_max") or _mval(cfg_map, "max_prefill_seqs") or plan.prefill_s_max or DEFAULT_PREFILL_S_MAX))
    max_ml = int(_mval(cfg_map, "max_model_len") or _mval(cfg_map, "max_seq_len") or plan.max_model_len or (ppr * bs))
    contract = build_prefill_contract_spec(
        q_buckets=pre_b, max_model_len=max_ml, page_size=bs,
        kv_num_blocks=ppr * kvr, s_max=s_max, cp_size=int(mc.prefill_cp_size), tp_size=int(mc.prefill_tp_size),
        assert_no_runtime_compile=bool(_mval(cfg_map, "assert_no_runtime_compile", False)),
    )
    exp_pm = int(_mval(cfg_map, "prefill_p_max") or plan.prefill_p_max or 0)
    if exp_pm > 0:
        contract = PrefillContractSpec(
            q_buckets=contract.q_buckets, q_chunk=contract.q_chunk, p_max=exp_pm, s_max=contract.s_max,
            page_size=contract.page_size, cp_size=contract.cp_size, tp_size=contract.tp_size,
            assert_no_runtime_compile=contract.assert_no_runtime_compile,
        )
    plan.prefill_q_buckets, plan.prefill_s_max, plan.prefill_p_max = contract.q_buckets, contract.s_max, contract.p_max
    c_mgr = cc.CompileCacheManager.from_runner_config(cfg_map, model_dir=str(_mval(cfg_map, "model_path") or ""), buckets=list(dec_b), pages_per_seq=ppr, num_layers=len(plan.layer_ids), page_size=bs)
    c_mgr.setup()
    return contract, dec_b, c_mgr


def pick_step_bucket_size(
    phase: str,
    positions: Any,
    slot_indices: Optional[Any],
    mc: sp.ParallelModeConfig,
    contract: PrefillContractSpec,
    decode_buckets: Sequence[int],
    *,
    block_tables: Optional[Any] = None,
    seq_lens: Optional[Sequence[int]] = None,
    pools: Optional[Dsv41SpmdPools] = None,
) -> int:
    del slot_indices
    n = max(1, len(positions))
    if phase == "prefill":
        return contract.pick_bucket(n, align=math.lcm(max(1, int(mc.prefill_cp_size)), max(1, int(mc.prefill_tp_size))))
    ppr_i = 1 if pools is None else int(pools.blocks_per_rank)
    kvr_i = 1 if pools is None else int(pools.kv_ranks)
    bs_i = 16 if pools is None else int(pools.block_size)
    if block_tables is not None:
        import numpy as np
        bt_2d = np.asarray(block_tables, dtype=np.int32)
        bt_2d = bt_2d[None, :] if bt_2d.ndim == 1 else bt_2d
        pos_list = [int(x) for x in positions]
        dec_sl = [int(seq_lens[i]) for i in range(n)] if seq_lens is not None else pos_list
        ranks = resolve_dsv41_dp_ranks([bt_2d[i] for i in range(n)], dec_sl, [1] * n, bs_i, kvr_i, ppr_i)
    else:
        ranks = [0] * n
    eff_n = resolve_decode_bucket_tokens(n, ranks, int(mc.decode_dp_size))
    if decode_buckets and eff_n > max(decode_buckets):
        raise achain.PreEnqueueError(f"decode_batch={eff_n} exceeds max bucket {max(decode_buckets)}")
    return bm.pick_bucket(eff_n, decode_buckets, label="decode_batch")


def run_multibatch_prefill(step_fn: Callable[..., Dsv41StepOutput], *, cu_q: Sequence[int], token_ids: Optional[Any], hidden_in: Optional[Any], stage_carry: Optional[Any], positions: Any, block_tables: Any, slot_indices: Optional[Any], image_mask: Optional[Any] = None) -> Dsv41StepOutput:
    """Deprecated thin wrapper forwarding packed multi-seq batch to `step_fn`."""
    return step_fn(cu_q=cu_q, token_ids=token_ids, hidden_in=hidden_in, stage_carry=stage_carry, positions=positions, block_tables=block_tables, slot_indices=slot_indices, image_mask=image_mask)
