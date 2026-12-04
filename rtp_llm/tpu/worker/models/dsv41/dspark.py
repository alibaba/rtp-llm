# -*- coding: utf-8 -*-
"""DeepSeek V4.1 DSpARK speculative draft runtime (unified 1-device and multi-DP SPMD)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import norms as base_norms, rope, sampling
from rtp_llm.tpu.worker.modules.hybrid.hyper_conn import mhc_collapse, mhc_post, mhc_pre
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.modules.speculative.dspark import (
    DsparkConfig,
    DsparkDraftPoolSpec,
    DsparkMhcLayerWeights,
    DsparkMhcWeights,
    dspark_phase_geometry,
    random_dspark_weights_jax,
    validate_dspark_pool_writes,
)
from rtp_llm.tpu.worker.runtime import aot_compile as aot, layer_compile as lcomp, spmd_mesh as sp
from rtp_llm.tpu.worker.runtime.async_spec_pipeline import PreEnqueueError
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    Dsv41AttnWeights,
    Dsv41FfnWeights,
    Dsv41HcWeights,
    Dsv41LayerWeights,
    Dsv41NormsWeights,
    Dsv41SharedExpertsWeights,
)
from .dp_pages import pack_dp_rank_slots, resolve_dsv41_dp_ranks
from .spmd_plan import Dsv41SpmdPlan, _layer_spec_tree, _place_by_spec
from .trunk import resolve_tp20_jit_config


class Dsv41DsparkSpmdWeights(NamedTuple):
    main_proj: Any
    main_norm: Any
    final_norm: Any
    embed: Any
    layers: Tuple[Dsv41LayerWeights, ...]


def _encode_swa_u8(kv_f32: Any) -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    u16 = lax.bitcast_convert_type(jnp.asarray(kv_f32, jnp.bfloat16), jnp.uint16)
    t, d = int(u16.shape[0]), int(u16.shape[1])
    if d != 512:
        u16 = jnp.pad(u16, ((0, 0), (0, max(0, 512 - d))))[:, :512]
    return jnp.stack([(u16 & 0xFF).astype(jnp.uint8).reshape(t, 2, 2, 128), (u16 >> 8).astype(jnp.uint8).reshape(t, 2, 2, 128)], axis=3).reshape(t, 2, 4, 128)


def _decode_swa_u8(f0: Any, f1: Any, head_dim: int = 512) -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    lo = jnp.concatenate((f0[..., 0::2, :], f1[..., 0::2, :]), axis=-2)
    hi = jnp.concatenate((f0[..., 1::2, :], f1[..., 1::2, :]), axis=-2)
    return lax.bitcast_convert_type(((hi.astype(jnp.uint16) << 8) | lo.astype(jnp.uint16)).reshape(*f0.shape[:-2], 512).astype(jnp.uint32) << 16, jnp.float32)[..., : int(head_dim)]


def _dspark_norm(x: Any, w: Any, eps: float) -> Any:
    return base_norms.pin_bf16(base_norms.rms_norm(x, w, eps=eps, pin=True, cast_before_scale=True, out_dtype=sbind.require_worker_jax()[2].float32), True)


class Dsv41DsparkPool:
    def __init__(self, spec: DsparkDraftPoolSpec) -> None:
        _, _, jnp = sbind.require_worker_jax()
        self.spec, self.num_layers, self.num_pages, self.page_size, self.rows_per_page = spec, int(spec.num_layers), int(spec.num_pages), int(spec.page_size), int(spec.rows_per_page)
        self._layers = [jnp.zeros(spec.layer_shape, dtype=jnp.uint8) for _ in range(int(spec.num_layers))]

    @property
    def layers(self) -> List[Any]:
        return self._layers

    def replace_layer(self, layer: int, updated: Any) -> None:
        self._layers[int(layer)] = updated


def _dspark_noncausal_swa(q: Any, new_kv: Any, pool: Any, kv_before: Any, bt: Any, cu_q: Any, sink: Any, *, sm_scale: float, win: int, ps: int, head_dim: int, q_max: int) -> Tuple[Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    rows = jnp.arange(int(q.shape[0]), dtype=jnp.int32)
    seq_r = jnp.searchsorted(cu_q[1:], rows, side="right")
    pg, rem = jnp.divmod(kv_before[seq_r] + (rows - cu_q[seq_r]), int(ps))
    blk, bits = bt[seq_r, jnp.clip(pg, 0, int(bt.shape[1]) - 1)], _encode_swa_u8(new_kv)
    pool = pool.at[blk, 2 * rem].set(bits[:, 0], mode="drop").at[blk, 2 * rem + 1].set(bits[:, 1], mode="drop")
    kb, ql = kv_before[seq_r], (cu_q[1:] - cu_q[:-1])[seq_r]
    kpos = jnp.maximum(kb - int(win), 0)[:, None] + jnp.arange(int(win) + max(1, int(q_max)), dtype=jnp.int32)[None, :]
    valid = kpos < (kb + ql)[:, None]
    kpg, krem = jnp.divmod(jnp.maximum(kpos, 0), int(ps))
    kblk = jnp.clip(bt[seq_r[:, None], jnp.clip(kpg, 0, int(bt.shape[1]) - 1)], 0, int(pool.shape[0]) - 1)
    keys = jnp.where(valid[:, :, None], _decode_swa_u8(pool[kblk, 2 * krem], pool[kblk, 2 * krem + 1], head_dim), jnp.float32(0.0))
    dots = jnp.where(valid[:, None, :], jnp.einsum("thd,twd->thw", q.astype(jnp.float32), keys, preferred_element_type=jnp.float32) * jnp.float32(sm_scale), jnp.float32(-1e9))
    m = jnp.max(dots, axis=-1)
    pw = jnp.where(valid[:, None, :], jnp.exp(dots - m[:, :, None]), jnp.float32(0.0))
    denom = jnp.maximum(jnp.sum(pw, axis=-1) + jnp.exp(sink.astype(jnp.float32)[None, :] - m), jnp.float32(1e-12))
    return (jnp.einsum("thw,twd->thd", pw, keys, preferred_element_type=jnp.float32) / denom[:, :, None]).astype(jnp.bfloat16), pool


def _dspark_layer_step(res: Any, prev_m: Any, lw: Dsv41LayerWeights, pool_l: Any, kv_b: Any, bt: Any, cu_q: Any, cos: Any, sin: Any, *, c: DsparkConfig, ps: int, q_max: int, comb_gated: bool, tp_ax: Optional[str] = None, tp_size: int = 1, ep_ax: Any = None, ep_size: int = 1) -> Tuple[Any, Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    tot, eps, rd, hd, loc_qh = int(res.shape[0]), float(c.rms_norm_eps), int(c.qk_rope_head_dim), int(c.head_dim), int(c.num_heads) // max(1, int(tp_size))
    y, post, comb, prev_m = mhc_pre(res, lw.hc.attn_fn, lw.hc.attn_scale, lw.hc.attn_base, prev_m, hc_mult=int(c.hc_mult), hc_sinkhorn_iters=int(c.hc_sinkhorn_iters), hc_eps=float(c.hc_eps), rms_eps=eps, comb_gated=comb_gated)
    h, a = _dspark_norm(y, lw.norms.attn_norm, eps), lw.attn
    q_a = _dspark_norm(base_norms.pin_bf16(h @ jnp.asarray(a.wq_a, jnp.float32).T, True), a.q_norm, eps)
    q_r = rope.apply_tail_rope(base_norms.pin_bf16(q_a @ jnp.asarray(a.wq_b, jnp.float32).T, True).reshape(tot, loc_qh, hd), cos, sin, rd)
    kv_r = rope.apply_tail_rope(_dspark_norm(base_norms.pin_bf16(h @ jnp.asarray(a.wkv, jnp.float32).T, True), a.kv_norm, eps), cos, sin, rd)
    a_out, pl = _dspark_noncausal_swa(q_r, kv_r, pool_l, kv_b, bt, cu_q, jnp.asarray(a.sink, jnp.float32), sm_scale=c.sm_scale, win=int(c.sliding_window), ps=ps, head_dim=hd, q_max=q_max)
    res = mhc_post(base_norms.pin_bf16(mla_dsa.grouped_o_proj(a_out, a, cos, sin, rope_dim=rd, o_groups=int(c.o_groups), o_lora_rank=int(c.o_lora_rank), tp_axis=tp_ax, tp_size=tp_size), True), res, post, comb)
    y2, post2, comb2, prev_m = mhc_pre(res, lw.hc.ffn_fn, lw.hc.ffn_scale, lw.hc.ffn_base, prev_m, hc_mult=int(c.hc_mult), hc_sinkhorn_iters=int(c.hc_sinkhorn_iters), hc_eps=float(c.hc_eps), rms_eps=eps, comb_gated=comb_gated)
    h2, ffn = _dspark_norm(y2, lw.norms.ffn_norm, eps), lw.ffn
    sh = ffn.shared_experts
    ids, wts = router.route_noaux_bias_topk(h2, ffn.gate, ffn.gate_bias, topk=int(c.num_experts_per_tok), route_scale=float(c.routed_scaling_factor), score_func=str(c.score_func), norm_topk_prob=bool(c.norm_topk_prob), return_ids_first=True)
    routed = ep_moe.ep_moe_allgather_gmm(h2, wts, ids, None, ffn.w2, ep_axis=(ep_ax if ep_size > 1 else None), ep_size=ep_size, tp_axis=tp_ax, tp_size=tp_size, n_routed=int(c.num_routed_experts), clamp_limit=float(c.swiglu_limit), w1=ffn.w1, w3=ffn.w3)
    return mhc_post(base_norms.pin_bf16(routed + base_norms.silu_mul(h2 @ sh.w1.T, h2 @ sh.w3.T, clamp_limit=float(c.swiglu_limit), jnp=jnp) @ sh.w2.T, True), res, post2, comb2), prev_m, pl


def _dspark_commit_layer_step(mx: Any, pool_l: Any, lw: Dsv41LayerWeights, cos: Any, sin: Any, blk: Any, rem: Any, c: DsparkConfig) -> Tuple[Any, Any]:
    bits = _encode_swa_u8(rope.apply_tail_rope(_dspark_norm(base_norms.pin_bf16(mx @ lw.attn.wkv.T, True), lw.attn.kv_norm, float(c.rms_norm_eps)), cos, sin, int(c.qk_rope_head_dim)))
    return mx, pool_l.at[blk, 2 * rem].set(bits[:, 0], mode="drop").at[blk, 2 * rem + 1].set(bits[:, 1], mode="drop")


def _normalize_dspark_layers(cfg: DsparkConfig, raw_layers: Sequence[DsparkMhcLayerWeights]) -> Tuple[Dsv41LayerWeights, ...]:
    jax, _, jnp = sbind.require_worker_jax()
    to_f32 = lambda x: None if x is None else jnp.asarray(x, jnp.float32)
    out: List[Dsv41LayerWeights] = []
    for lw in raw_layers:
        a = lw.attn
        attn = jax.tree_util.tree_map(
            to_f32,
            Dsv41AttnWeights(
                wq_a=a.wq_a, q_norm=a.q_norm, wq_b=a.wq_b, wkv=a.wkv, kv_norm=a.kv_norm,
                wo_a=a.wo_a, wo_b=a.wo_b, wo_a_scale=a.wo_a_scale, wo_b_scale=a.wo_b_scale, sink=a.sink,
            ),
            is_leaf=lambda x: x is None,
        )
        norms = Dsv41NormsWeights(attn_norm=to_f32(lw.norms.attn_norm), ffn_norm=to_f32(lw.norms.ffn_norm))
        hc = jax.tree_util.tree_map(
            to_f32,
            Dsv41HcWeights(
                attn_fn=lw.hc.attn_fn, attn_scale=lw.hc.attn_scale, attn_base=lw.hc.attn_base,
                ffn_fn=lw.hc.ffn_fn, ffn_scale=lw.hc.ffn_scale, ffn_base=lw.hc.ffn_base,
            ),
            is_leaf=lambda x: x is None,
        )
        sh = lw.ffn.shared
        shared = Dsv41SharedExpertsWeights(w1=to_f32(sh[0]), w3=to_f32(sh[1]), w2=to_f32(sh[2]))
        exps = lw.ffn.experts
        n_e = int(cfg.num_routed_experts)
        ffn = Dsv41FfnWeights(
            gate=to_f32(lw.ffn.gate),
            gate_bias=to_f32(lw.ffn.gate_bias),
            shared_experts=shared,
            w1=jnp.stack([jnp.asarray(exps[e][0], jnp.float32) for e in range(n_e)]),
            w3=jnp.stack([jnp.asarray(exps[e][1], jnp.float32) for e in range(n_e)]),
            w2=jnp.stack([jnp.asarray(exps[e][2], jnp.float32) for e in range(n_e)]),
        )
        out.append(Dsv41LayerWeights(attn=attn, norms=norms, hc=hc, ffn=ffn))
    return tuple(out)


class Dsv41DsparkSpmdRuntime:
    def __init__(self, *, cfg: DsparkConfig, weights: DsparkMhcWeights, decode_mesh: Any, ep_mesh: Any, stage_devices: Sequence[Any], dp_size: int, tp_size: int, ep_size: int, decode_buckets: Sequence[int] = (4, 8), aot_dispatch: bool = False, comb_gated: bool = False, blocks_per_rank: int = 8, page_size: int = 16, pool: Optional[Dsv41DsparkPool] = None) -> None:
        jax, _, jnp = sbind.require_worker_jax()
        self.cfg, self.decode_mesh, self.ep_mesh, self.stage_devices = cfg, decode_mesh, ep_mesh, tuple(stage_devices)
        self.dp_size, self.tp_size, self.ep_size = max(1, int(dp_size)), max(1, int(tp_size)), max(1, int(ep_size))
        self.decode_buckets, self.comb_gated, self.page_size, self.blocks_per_rank = tuple(sorted(set(int(b) for b in decode_buckets))), bool(comb_gated), int(page_size), int(blocks_per_rank)
        self._aot, self.compile_count, self._pool = (aot.AotDispatcher() if aot_dispatch else None), 0, (pool if self.dp_size == 1 else None)
        self._ep_ax = ("dp", "tp") if (self.dp_size > 1 and self.tp_size > 1) else ("dp" if self.dp_size > 1 else ("tp" if self.tp_size > 1 else None))
        tp_ax, rep, norm_l = ("tp" if self.tp_size > 1 else None), sp.make_sharding(decode_mesh, ()), _normalize_dspark_layers(cfg, weights.layers)
        self._lsp = tuple(_layer_spec_tree(l, tp_ax=tp_ax, ep_ax=self._ep_ax, tp_sz=self.tp_size, ep_on=self.ep_size > 1, o_groups=int(cfg.o_groups)) for l in norm_l)
        put_rep = lambda x: jax.device_put(jnp.asarray(x, jnp.float32), rep)
        self._weights = Dsv41DsparkSpmdWeights(
            main_proj=put_rep(weights.main_proj),
            main_norm=put_rep(weights.main_norm),
            final_norm=put_rep(weights.final_norm),
            embed=put_rep(weights.embed),
            layers=tuple(_place_by_spec(l, s, decode_mesh) for l, s in zip(norm_l, self._lsp)),
        )
        pool_sh = sp.make_sharding(decode_mesh, ("dp", None, None, None, None) if self.dp_size > 1 else ())
        self._pools = [jax.device_put(jnp.zeros((self.dp_size, self.blocks_per_rank, (self.page_size + 4) * 2, 4, 128), jnp.uint8), pool_sh) for _ in range(int(cfg.num_layers))]
        if self._pool is not None:
            for li, pl in enumerate(self._pools):
                self._pool.replace_layer(li, pl[0])
        self._layer_exec = lcomp.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, label="dsv41_dspark_spmd")
        self.layer_exec = self._layer_exec
        self._layer_groups = lcomp.plan_layer_groups(("dspark_mhc",) * int(cfg.num_layers))

    def _set_pool_layer(self, g: lcomp.LayerGroupSpec, st: Any) -> None:
        li = g.layer_indices[0]
        self._pools[li] = st
        if self._pool is not None:
            self._pool.replace_layer(li, st[0])

    def _wrap_dp(self, body: Callable[..., Any], in_sp: Tuple[Any, ...], out_sp: Any) -> Callable[..., Any]:
        jax, _, _ = sbind.require_worker_jax()

        def _call(*args: Any) -> Any:
            self.compile_count += 1
            return sp.shard_map_compat(jax, body, mesh=self.decode_mesh, in_specs=in_sp, out_specs=out_sp)(*args)

        return _call

    def commit_forward(self, inputs: Mapping[str, Any], hiddens: Any, slot_indices: Optional[Sequence[int]] = None, *, return_device: bool = False) -> Any:
        import numpy as np
        from jax.sharding import PartitionSpec as P

        del slot_indices
        jax, _, jnp = sbind.require_worker_jax()
        geo = dspark_phase_geometry(inputs)
        is_jax_h = type(hiddens).__module__.startswith(("jax", "jaxlib"))
        seq_ranks = resolve_dsv41_dp_ranks(geo.block_tables, geo.kv_before, geo.q_lens, self.page_size, self.dp_size, self.blocks_per_rank)
        tok_ranks = [seq_ranks[si] for si in range(geo.num_seqs) for _ in range(geo.cu_q[si], geo.cu_q[si + 1])]
        max_c = max(Counter(tok_ranks).values()) if tok_ranks else 0
        eff_t = max(geo.total_tokens, max_c * self.dp_size) if self.dp_size > 1 else geo.total_tokens
        if self.decode_buckets and eff_t > max(self.decode_buckets):
            raise PreEnqueueError(f"dspark commit tokens={eff_t} exceeds max bucket {max(self.decode_buckets)}")
        b_tgt = next((b for b in self.decode_buckets if b >= eff_t), eff_t)
        locs, b_pr, b_pad = pack_dp_rank_slots(tok_ranks, self.dp_size, b_tgt)
        blks = [int(geo.block_tables[si][geo.positions[j] // self.page_size]) % self.blocks_per_rank for si in range(geo.num_seqs) for j in range(geo.cu_q[si], geo.cu_q[si + 1])]
        p_p, v_p, blk_p, pidx = np.zeros((b_pad,), np.int32), np.zeros((b_pad,), bool), np.zeros((b_pad,), np.int32), np.zeros((geo.total_tokens,), np.int32)
        for i, (r, lr) in enumerate(locs):
            d = r * b_pr + lr
            pidx[i], p_p[d], v_p[d], blk_p[d] = d, geo.positions[i], True, blks[i]
        dp_ax, c, ps = ("dp" if self.dp_size > 1 else None), self.cfg, self.page_size
        r1, r2, psp = (P(dp_ax) if dp_ax else P()), (P(dp_ax, None) if dp_ax else P()), (P(dp_ax, None, None, None, None) if dp_ax else P())
        sh1, sh2 = sp.make_sharding(self.decode_mesh, ("dp",) if self.dp_size > 1 else ()), sp.make_sharding(self.decode_mesh, ("dp", None) if self.dp_size > 1 else ())
        if is_jax_h:
            h_w = tuple(int(d) for d in hiddens.shape)[-1]
            pack_k = ("dspark_commit", "pack_dev", b_pad, geo.total_tokens, h_w)
            f_d = self._layer_exec.run_stage(pack_k, lambda _bp=b_pad, _hw=h_w: (lambda h_i, dst: jnp.zeros((_bp, _hw), jnp.float32).at[dst].set(jnp.atleast_2d(jnp.asarray(h_i, jnp.float32))[: int(dst.shape[0])])), (hiddens, jax.device_put(pidx, sp.make_sharding(self.decode_mesh, ()))), out_shardings=sh2)
        else:
            flat = np.atleast_2d(np.asarray(hiddens, np.float32))
            f_p = np.zeros((b_pad, flat.shape[1]), np.float32)
            for i, d in enumerate(pidx):
                f_p[int(d)] = flat[i]
            f_d = jax.device_put(f_p, sh2)
        p_d, v_d, b_d = jax.device_put(p_p, sh1), jax.device_put(v_p, sh1), jax.device_put(blk_p, sh1)
        proj_k = ("dspark_commit", "proj", b_pad)

        def _build_proj() -> Callable[..., Any]:
            def _pb(feats: Any, pos: Any, val: Any, pg_blk: Any, pw: Tuple[Any, Any]) -> Tuple[Any, Any, Any, Any, Any]:
                mx = _dspark_norm(base_norms.pin_bf16(jnp.atleast_2d(jnp.asarray(feats, jnp.float32)) @ jnp.asarray(pw[0], jnp.float32).T, True), pw[1], float(c.rms_norm_eps))
                cos, sin = rope.rope_cos_sin(pos, int(c.qk_rope_head_dim), float(c.rope_theta), jnp=jnp)
                return mx, cos, sin, jnp.where(val, pg_blk, jnp.int32(self.blocks_per_rank)), pos % ps

            return self._wrap_dp(_pb, (r2, r1, r1, r1, (P(), P())), (r2, r2, r2, r1, r1))

        pw_s = (self._weights.main_proj, self._weights.main_norm)
        self._layer_exec.get_or_build(proj_k, _build_proj)
        mx, cos, sin, blk_d, rem_d = self._layer_exec.call_executable(proj_k, (f_d, p_d, v_d, b_d, pw_s), aot_head=(f_d, p_d, v_d, b_d), aot_stable=pw_s, aot_tail=())

        def _build_cl(_grp: Any) -> Callable[..., Any]:
            def _cl(mx_i: Any, pl: Any, lw: Any, co: Any, si: Any, bl: Any, rm: Any) -> Tuple[Any, Any]:
                mx_o, p0 = _dspark_commit_layer_step(mx_i, pl[0], lw, co, si, bl, rm, c)
                return mx_o, p0[None]

            return self._wrap_dp(_cl, (r2, psp, self._lsp[0], r2, r2, r1, r1), (r2, psp))

        mx, _ = self._layer_exec.run_groups(
            mx,
            self._layer_groups,
            phase="dspark_commit",
            bucket_key=b_pad,
            get_group_weights=lambda g: self._weights.layers[g.layer_indices[0]],
            get_group_state=lambda g: self._pools[g.layer_indices[0]],
            set_group_state=self._set_pool_layer,
            build_group_fn=_build_cl,
            shared_args=(cos, sin, blk_d, rem_d),
            donate_argnums=(1,),
        )
        if return_device:
            return self._layer_exec.run_stage(("dspark_commit", "unpad", b_pad, geo.total_tokens), lambda: (lambda a, idx: a[idx]), (mx, jax.device_put(pidx, sp.make_sharding(self.decode_mesh, ()))))
        return np.asarray(jax.device_get(mx), np.float32)[pidx]

    def propose_forward(self, inputs: Mapping[str, Any], slot_indices: Optional[Sequence[int]] = None, *, return_device: bool = False) -> Any:
        import numpy as np
        from jax.sharding import PartitionSpec as P

        jax, _, jnp = sbind.require_worker_jax()
        geo = dspark_phase_geometry(inputs)
        q_w = max(geo.q_lens) if geo.q_lens else 1
        is_ragged = any(q != q_w for q in geo.q_lens)
        if is_ragged and self.dp_size > 1:
            raise ValueError(f"SPMD DSpARK propose requires uniform q_lens, got {geo.q_lens}")
        bt_w = max(1, max(len(r) for r in geo.block_tables))
        dp_ax, tp_ax, c, ps = ("dp" if self.dp_size > 1 else None), ("tp" if self.tp_size > 1 else None), self.cfg, self.page_size
        r1, r2, r3, psp = (P(dp_ax) if dp_ax else P()), (P(dp_ax, None) if dp_ax else P()), (P(dp_ax, None, None) if dp_ax else P()), (P(dp_ax, None, None, None, None) if dp_ax else P())
        sh1, sh2 = sp.make_sharding(self.decode_mesh, ("dp",) if self.dp_size > 1 else ()), sp.make_sharding(self.decode_mesh, ("dp", None) if self.dp_size > 1 else ())
        if is_ragged:
            validate_dspark_pool_writes(geo.kv_lens, geo.block_tables, ps, self.blocks_per_rank)
            s_pad, tok_pad = geo.num_seqs, geo.total_tokens
            t_p, p_p, kv_p = np.asarray(geo.token_ids, np.int32), np.asarray(geo.positions, np.int32), np.asarray(geo.kv_before, np.int32)
            bt_p = np.asarray([[int(b) % self.blocks_per_rank for b in r] + [self.blocks_per_rank] * (bt_w - len(r)) for r in geo.block_tables], np.int32)
            cu_d: Optional[Any] = jax.device_put(np.asarray(geo.cu_q, np.int32), sh1)
            pidx = np.arange(geo.total_tokens, dtype=np.int32)
            bkey: Any = ("ragged", s_pad, tok_pad, q_w, bt_w)
        else:
            del slot_indices
            seq_ranks = resolve_dsv41_dp_ranks(geo.block_tables, geo.kv_before, geo.q_lens, self.page_size, self.dp_size, self.blocks_per_rank)
            max_c = max(Counter(seq_ranks).values()) if seq_ranks else 0
            eff_t = max(geo.num_seqs * q_w, max_c * q_w * self.dp_size) if self.dp_size > 1 else geo.num_seqs * q_w
            if self.decode_buckets and eff_t > max(self.decode_buckets):
                raise PreEnqueueError(f"dspark propose tokens={eff_t} exceeds max bucket {max(self.decode_buckets)}")
            b_tgt = next((b for b in self.decode_buckets if b >= eff_t), eff_t)
            slocs, s_pr, s_pad = pack_dp_rank_slots(seq_ranks, self.dp_size, b_tgt, unit=q_w)
            tok_pad, cu_d = s_pad * q_w, None
            t_p, p_p, kv_p, bt_p, pidx = np.zeros((tok_pad,), np.int32), np.zeros((tok_pad,), np.int32), np.zeros((s_pad,), np.int32), np.full((s_pad, bt_w), self.blocks_per_rank, np.int32), np.zeros((geo.total_tokens,), np.int32)
            for i, (r, lr) in enumerate(slocs):
                ds = r * s_pr + lr
                kv_p[ds] = geo.kv_before[i]
                for j, b in enumerate(geo.block_tables[i]):
                    bt_p[ds, j] = int(b) % self.blocks_per_rank
                for j in range(q_w):
                    t_p[ds * q_w + j], p_p[ds * q_w + j], pidx[geo.cu_q[i] + j] = geo.token_ids[geo.cu_q[i] + j], geo.positions[geo.cu_q[i] + j], ds * q_w + j
            bkey = (s_pad, q_w, bt_w)
        t_d, p_d, kv_d, bt_d = jax.device_put(t_p, sh1), jax.device_put(p_p, sh1), jax.device_put(kv_p, sh1), jax.device_put(bt_p, sh2)
        emb_k = ("dspark_propose", "embed", tok_pad)

        def _build_emb() -> Callable[..., Any]:
            def _eb(toks: Any, pos: Any, emb_w: Any) -> Tuple[Any, Any, Any, Any]:
                x = base_norms.pin_bf16(jnp.asarray(emb_w, jnp.float32)[toks], True)
                res = jnp.broadcast_to(x[:, None, :], (int(toks.shape[0]), int(c.hc_mult), int(c.hidden_size)))
                prev_m = jnp.zeros((int(toks.shape[0]), int(c.hc_mult)), jnp.float32).at[:, 0].set(jnp.float32(1.0))
                cos, sin = rope.rope_cos_sin(pos, int(c.qk_rope_head_dim), float(c.rope_theta), jnp=jnp)
                return res, prev_m, cos, sin

            return self._wrap_dp(_eb, (r1, r1, P()), (r3, r2, r2, r2))

        emb_w = self._weights.embed
        self._layer_exec.get_or_build(emb_k, _build_emb)
        res, prev_m, cos, sin = self._layer_exec.call_executable(emb_k, (t_d, p_d, emb_w), aot_head=(t_d, p_d), aot_stable=emb_w, aot_tail=())

        def _build_pl(_grp: Any) -> Callable[..., Any]:
            if is_ragged:
                def _pl_r(h_c: Tuple[Any, Any], pl: Any, lw: Any, kv_b: Any, bt: Any, cu_q: Any, co: Any, si: Any) -> Tuple[Tuple[Any, Any], Any]:
                    nr, npm, p0 = _dspark_layer_step(h_c[0], h_c[1], lw, pl[0], kv_b, bt, cu_q, co, si, c=c, ps=ps, q_max=q_w, comb_gated=self.comb_gated, tp_ax=tp_ax, tp_size=self.tp_size, ep_ax=self._ep_ax, ep_size=self.ep_size)
                    return (nr, npm), p0[None]

                return self._wrap_dp(_pl_r, ((r3, r2), psp, self._lsp[0], r1, r2, r1, r2, r2), ((r3, r2), psp))

            def _pl(h_c: Tuple[Any, Any], pl: Any, lw: Any, kv_b: Any, bt: Any, co: Any, si: Any) -> Tuple[Tuple[Any, Any], Any]:
                cu_q = jnp.arange(int(kv_b.shape[0]) + 1, dtype=jnp.int32) * jnp.int32(q_w)
                nr, npm, p0 = _dspark_layer_step(h_c[0], h_c[1], lw, pl[0], kv_b, bt, cu_q, co, si, c=c, ps=ps, q_max=q_w, comb_gated=self.comb_gated, tp_ax=tp_ax, tp_size=self.tp_size, ep_ax=self._ep_ax, ep_size=self.ep_size)
                return (nr, npm), p0[None]

            return self._wrap_dp(_pl, ((r3, r2), psp, self._lsp[0], r1, r2, r2, r2), ((r3, r2), psp))

        sh_args = (kv_d, bt_d, cu_d, cos, sin) if is_ragged else (kv_d, bt_d, cos, sin)
        (res, prev_m), _ = self._layer_exec.run_groups(
            (res, prev_m),
            self._layer_groups,
            phase="dspark_propose",
            bucket_key=bkey,
            get_group_weights=lambda g: self._weights.layers[g.layer_indices[0]],
            get_group_state=lambda g: self._pools[g.layer_indices[0]],
            set_group_state=self._set_pool_layer,
            build_group_fn=_build_pl,
            shared_args=sh_args,
            donate_argnums=(1,),
        )
        fn_k, fn_w = ("dspark_propose", "final_norm", tok_pad), self._weights.final_norm
        self._layer_exec.get_or_build(fn_k, lambda: self._wrap_dp(lambda r_i, pm_i, fw: _dspark_norm(mhc_collapse(r_i, pm_i), fw, float(c.rms_norm_eps)), (r3, r2, P()), r2))
        out = self._layer_exec.call_executable(fn_k, (res, prev_m, fn_w), aot_head=(res, prev_m), aot_stable=fn_w, aot_tail=())
        if return_device:
            return self._layer_exec.run_stage(("dspark_propose", "unpad", tok_pad, geo.total_tokens), lambda: (lambda a, idx: a[idx]), (out, jax.device_put(pidx, sp.make_sharding(self.decode_mesh, ()))))
        return np.asarray(jax.device_get(out), np.float32)[pidx]

    def sample_tokens(self, hiddens: Any, lm_head: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        if float(temperature) <= 0.0:
            return sampling.compiled_greedy_sample_chunked(hiddens, lm_head, chunk_rows=chunk_rows)
        return sampling.compiled_sample_tokens(hiddens, lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)


class Dsv41DsparkProposer:
    def __init__(self, cfg: DsparkConfig, weights: DsparkMhcWeights, pool: Dsv41DsparkPool, *, comb_gated: bool = False) -> None:
        _, _, jnp = sbind.require_worker_jax()
        self.cfg = cfg
        self.weights: Optional[DsparkMhcWeights] = weights._replace(
            main_proj=jnp.asarray(weights.main_proj, jnp.float32),
            main_norm=jnp.asarray(weights.main_norm, jnp.float32),
            final_norm=jnp.asarray(weights.final_norm, jnp.float32),
            embed=None if weights.embed is None else jnp.asarray(weights.embed, jnp.float32),
        )
        self.pool, self._comb_gated = pool, bool(comb_gated)
        self._spmd_jit_rt: Optional[Dsv41DsparkSpmdRuntime] = None
        self._layer_exec: Optional[lcomp.CompiledLayerExecutor] = None
        self.layer_exec: Optional[lcomp.CompiledLayerExecutor] = None

    @classmethod
    def from_spmd_runtime(cls, cfg: DsparkConfig, pool: Dsv41DsparkPool, rt: Dsv41DsparkSpmdRuntime, *, comb_gated: bool = False) -> "Dsv41DsparkProposer":
        obj = cls.__new__(cls)
        obj.cfg, obj.weights, obj.pool, obj._comb_gated = cfg, None, pool, bool(comb_gated)
        obj._spmd_jit_rt, obj._layer_exec, obj.layer_exec = rt, rt._layer_exec, rt._layer_exec
        return obj

    def setup_spmd_jit(self, spmd_plan: Optional[Dsv41SpmdPlan] = None, cfg_map: Optional[Mapping[str, Any]] = None) -> Dsv41DsparkSpmdRuntime:
        jax, _, _ = sbind.require_worker_jax()
        m, tp20 = cfg_map or {}, resolve_tp20_jit_config(cfg_map)
        if spmd_plan is not None:
            mc, dm, em, devs = spmd_plan.mode_cfg, spmd_plan.decode_mesh, spmd_plan.ep_mesh, spmd_plan.stage_devices
            dp, tp, ep = int(mc.decode_dp_size), int(mc.decode_tp_size), int(mc.decode_ep_size)
        else:
            devs = (sp.select_worker_devices(jax.devices(), m)[0],)
            dm, em, dp, tp, ep = sp.build_stage_mesh(devs, (1, 1), ("dp", "tp"), ring_order=False), sp.build_stage_mesh(devs, (1,), ("ep",), ring_order=False), 1, 1, 1
        assert self.weights is not None
        self._spmd_jit_rt = Dsv41DsparkSpmdRuntime(cfg=self.cfg, weights=self.weights, decode_mesh=dm, ep_mesh=em, stage_devices=devs, dp_size=dp, tp_size=tp, ep_size=ep, decode_buckets=tp20.decode_buckets, aot_dispatch=tp20.aot_dispatch, comb_gated=self._comb_gated, blocks_per_rank=max(int(self.pool.num_pages), 4), page_size=int(self.pool.page_size), pool=(self.pool if dp == 1 else None))
        self._layer_exec = self.layer_exec = self._spmd_jit_rt._layer_exec
        return self._spmd_jit_rt

    def _ensure_rt(self) -> Dsv41DsparkSpmdRuntime:
        return self._spmd_jit_rt if self._spmd_jit_rt is not None else self.setup_spmd_jit(None, None)

    def commit_forward(self, inputs: Mapping[str, Any], hiddens: Any, *, return_device: bool = False) -> Any:
        return self._ensure_rt().commit_forward(inputs, hiddens, slot_indices=inputs.get("slot_indices"), return_device=return_device)

    def propose_forward(self, inputs: Mapping[str, Any], *, return_device: bool = False) -> Any:
        return self._ensure_rt().propose_forward(inputs, slot_indices=inputs.get("slot_indices"), return_device=return_device)

    def sample_tokens(self, hiddens: Any, lm_head: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        return self._ensure_rt().sample_tokens(hiddens, lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)


def load_dsv41_dspark_weights(cfg: DsparkConfig, *, model_dir: str = "", embed_weight: Any = None, final_norm_weight: Any = None, seed: int = 0) -> DsparkMhcWeights:
    del model_dir
    _, _, jnp = sbind.require_worker_jax()
    raw = random_dspark_weights_jax(cfg, seed=int(seed), dtype_str="float32")
    assert type(raw) is DsparkMhcWeights
    w = raw
    if embed_weight is not None:
        w = w._replace(embed=jnp.asarray(embed_weight, dtype=jnp.float32))
    if final_norm_weight is not None:
        w = w._replace(final_norm=jnp.asarray(final_norm_weight, dtype=jnp.float32))
    return w


def build_spmd_dspark_runtime(cfg: DsparkConfig, spec: DsparkDraftPoolSpec, *, spmd_plan: Optional[Dsv41SpmdPlan], cfg_map: Mapping[str, Any], embed_weight: Any = None, final_norm_weight: Any = None, comb_gated: bool = False) -> Dsv41DsparkProposer:
    prop = Dsv41DsparkProposer(cfg, load_dsv41_dspark_weights(cfg, embed_weight=embed_weight, final_norm_weight=final_norm_weight), Dsv41DsparkPool(spec), comb_gated=comb_gated)
    if spmd_plan is not None or bool(cfg_map.get("tp20_jit_buckets") or cfg_map.get("aot_dispatch")):
        prop.setup_spmd_jit(spmd_plan, cfg_map)
    return prop
