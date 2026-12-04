# -*- coding: utf-8 -*-
"""Kimi-Linear compiled SPMD MTP speculative draft proposer and commit/propose executor."""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_SEED_HIDDENS,
    MTP_INPUT_SEED_TOKENS,
    MTP_INPUT_SKIP_WIRE_HIDDENS,
    TensorPayload,
)
from rtp_llm.tpu.worker.modules.base import norms as base_norms, rope as base_rope, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import aot_compile, async_chain, batch_meta, bf16_wire, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import safetensors_io
from rtp_llm.tpu.worker.models.kimi.config import (
    KimiMtpConfig,
    _jax_triad,
    choose_bucket,
    mesh_cache_key,
    require_worker_jax,
)
from rtp_llm.tpu.worker.models.kimi.ops import _pack_dp_ranks, _safe_softmax_exp


class KimiMtpHeadWeights(NamedTuple):
    enorm: Any
    hnorm: Any
    eh_proj: Any
    ln1: Any
    q_proj: Any
    k_proj: Any
    v_proj: Any
    q_norm: Any
    k_norm: Any
    o_proj: Any
    ln2: Any
    gate_up: Any
    down_proj: Any
    final_norm: Any


def _load_or_random_mtp_head(model_path: str, cfg: KimiMtpConfig, seed: int = 0) -> Tuple[KimiMtpHeadWeights, str]:
    import numpy as np

    h, nh, kvh = int(cfg.hidden_size), int(cfg.num_heads), int(cfg.num_kv_heads)
    hd, inter = int(cfg.head_dim), int(cfg.intermediate_size)
    p = f"model.layers.{int(cfg.draft_layer_idx)}."
    cmap = {
        "enorm": "enorm.weight",
        "hnorm": "hnorm.weight",
        "eh_proj": "eh_proj.weight",
        "ln1": "input_layernorm.weight",
        "q_proj": "self_attn.q_proj.weight",
        "k_proj": "self_attn.k_proj.weight",
        "v_proj": "self_attn.v_proj.weight",
        "q_norm": "self_attn.q_norm.weight",
        "k_norm": "self_attn.k_norm.weight",
        "o_proj": "self_attn.o_proj.weight",
        "ln2": "post_attention_layernorm.weight",
        "gate_proj": "mlp.gate_proj.weight",
        "up_proj": "mlp.up_proj.weight",
        "down_proj": "mlp.down_proj.weight",
        "final_norm": "shared_head.norm.weight",
    }
    try:
        if os.path.isdir(str(model_path)):
            refs = safetensors_io.load_shard_refs(model_path, indexed=False)
            if all((p + v) in refs for v in cmap.values()):
                raw = {k: safetensors_io.read_tensor(model_path, refs[p + v], bf16_as_u16=False) for k, v in cmap.items()}
                return (
                    KimiMtpHeadWeights(
                        enorm=raw["enorm"],
                        hnorm=raw["hnorm"],
                        eh_proj=raw["eh_proj"],
                        ln1=raw["ln1"],
                        q_proj=raw["q_proj"],
                        k_proj=raw["k_proj"],
                        v_proj=raw["v_proj"],
                        q_norm=raw["q_norm"],
                        k_norm=raw["k_norm"],
                        o_proj=raw["o_proj"],
                        ln2=raw["ln2"],
                        gate_up=np.concatenate([raw["gate_proj"], raw["up_proj"]], axis=0),
                        down_proj=raw["down_proj"],
                        final_norm=raw["final_norm"],
                    ),
                    "checkpoint_nextn",
                )
    except Exception:  # noqa: BLE001
        pass
    rng = np.random.default_rng(int(seed))
    w = lambda *s: rng.standard_normal(s, dtype=np.float32) * 0.02
    o = lambda n: np.ones((n,), dtype=np.float32)
    return (
        KimiMtpHeadWeights(
            enorm=o(h),
            hnorm=o(h),
            eh_proj=w(h, 2 * h),
            ln1=o(h),
            q_proj=w(nh * hd, h),
            k_proj=w(kvh * hd, h),
            v_proj=w(kvh * hd, h),
            q_norm=o(hd),
            k_norm=o(hd),
            o_proj=w(h, nh * hd),
            ln2=o(h),
            gate_up=w(2 * inter, h),
            down_proj=w(h, inter),
            final_norm=o(h),
        ),
        "fabricated_random",
    )


def _to_jax_bf16(t: Any, jnp: Any) -> Any:
    if pd_wire.is_jax_array(t):
        return t.astype(jnp.bfloat16)
    import numpy as np

    if type(t) is np.ndarray:
        return jnp.asarray(t).astype(jnp.bfloat16)
    return jnp.asarray(np.asarray(t, dtype=np.float32)).astype(jnp.bfloat16)


def _wire_u16(w: Any) -> Any:
    p = TensorPayload.from_wire(w)
    p.validate()
    return bf16_wire.wire_to_bf16_u16(bytes(p.data), p.shape)


class KimiMtpSpmdExecutor(mod_mtp.MtpDraftRunnerBase):
    def __init__(
        self,
        *,
        cfg: Any,
        head: Any,
        embed_jax: Any,
        num_blocks: int,
        page_size: int,
        devices: Sequence[Any],
        spmd_engine: Optional[Any] = None,
        decode_buckets: Sequence[int] = (1, 2, 4, 8),
        prefill_buckets: Sequence[int] = (8, 16, 32, 64),
        aot_enabled: bool = True,
    ) -> None:
        from jax.sharding import PartitionSpec as P

        jax, jnp, _ = _jax_triad()
        self.cfg = cfg
        self.num_blocks = int(num_blocks)
        self.page_size = int(page_size)
        dv = [int(b) for b in decode_buckets if int(b) > 0]
        pv = [int(b) for b in prefill_buckets if int(b) > 0]
        self.decode_buckets = batch_meta.positive_buckets(dv, "decode_buckets") if dv else (1,)
        self.prefill_buckets = batch_meta.positive_buckets(pv, "prefill_buckets") if pv else (16,)
        self._aot = aot_compile.AotDispatcher() if aot_enabled else None
        self._compile_cache: Dict[Any, Any] = {}
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(
            jax=jax, aot_dispatcher=self._aot, label="kimi_mtp"
        )
        if spmd_engine is not None:
            self.dp_size = int(spmd_engine.parallel_plan.mode_cfg.decode_dp_size)
            self.tp_size = int(spmd_engine.parallel_plan.mode_cfg.decode_tp_size)
            self.mesh = spmd_engine.mesh_for_phase("decode")
        else:
            self.dp_size = 1
            self.tp_size = 1
            self.mesh = spmd_mesh.build_stage_mesh([devices[0]], (1,), ("tp",), ring_order=False)
        self._P = P
        self.dp_ax = "dp" if self.dp_size > 1 else None
        self.tp_ax = "tp" if self.tp_size > 1 else None
        self.vocab_sharded = self.tp_size > 1 and int(cfg.vocab_size) % self.tp_size == 0
        self.mlp_sharded = self.tp_size > 1 and int(cfg.intermediate_size) % self.tp_size == 0
        self.attn_sharded = self.tp_size > 1 and int(cfg.num_heads) % self.tp_size == 0 and int(cfg.num_kv_heads) % self.tp_size == 0
        tpv = self.tp_ax if self.vocab_sharded else None
        tpm = self.tp_ax if self.mlp_sharded else None
        tpa = self.tp_ax if self.attn_sharded else None
        if type(head) is KimiMtpHeadWeights:
            hw = head
        else:
            pm = head if type(head) is dict else head.params
            hw = KimiMtpHeadWeights(
                enorm=pm["enorm"], hnorm=pm["hnorm"], eh_proj=pm["eh_proj"], ln1=pm["ln1"],
                q_proj=pm["q_proj"], k_proj=pm["k_proj"], v_proj=pm["v_proj"],
                q_norm=pm["q_norm"], k_norm=pm["k_norm"], o_proj=pm["o_proj"], ln2=pm["ln2"],
                gate_up=pm["gate_up"], down_proj=pm["down_proj"], final_norm=pm["final_norm"],
            )
        inter = int(cfg.intermediate_size)
        raw_e = [(embed_jax.astype(jnp.bfloat16), (tpv, None))] + [
            (_to_jax_bf16(v, jnp), sp)
            for v, sp in (
                (hw.enorm, ()),
                (hw.hnorm, ()),
                (hw.eh_proj, ()),
                (hw.ln1, ()),
                (hw.q_proj, (tpa, None)),
                (hw.k_proj, (tpa, None)),
                (hw.v_proj, (tpa, None)),
                (hw.q_norm, ()),
                (hw.k_norm, ()),
                (hw.o_proj, (None, tpa)),
                (hw.ln2, ()),
                (hw.gate_up[:inter], (tpm, None)),
                (hw.gate_up[inter:], (tpm, None)),
                (hw.down_proj, (None, tpm)),
                (hw.final_norm, ()),
            )
        ]
        self._sw_specs = tuple(P(*s) for _, s in raw_e)
        self._sw = tuple(spmd_mesh.shard_array(a, self.mesh, s) for a, s in raw_e)
        if self.dp_size > 1 and self.num_blocks % self.dp_size != 0:
            raise ValueError(f"MTP DP={self.dp_size} requires num_blocks={self.num_blocks} divisible by dp_size")
        self._kv_ppr = self.num_blocks // max(1, self.dp_size)
        self._kv_spec = P(self.dp_ax, None, tpa, None)
        self.kv_pool = spmd_mesh.shard_array(
            jnp.zeros((self.num_blocks, self.page_size, 2 * int(cfg.num_kv_heads), int(cfg.head_dim)), jnp.bfloat16),
            self.mesh,
            tuple(self._kv_spec),
        )
        self._pack_jits: Dict[Any, Any] = {}

    def _draft_layer_math(
        self,
        tok_l: Any,
        pos_l: Any,
        paired_l: Any,
        kv_pool_l: Any,
        sw: Any,
        *,
        cu_q_l: Any,
        kv_ends_l: Any,
        pages_l: Any,
        valid_seq_l: Any,
        valid_tok_l: Any,
        max_pg: int,
        jnp: Any,
        lax: Any,
    ) -> Tuple[Any, Any, Any]:
        embed_l, enorm, hnorm, eh_proj, ln1, qp, kp, vp, qn, kn, op, ln2, gp, up, dp, fn_w = sw
        c, f32, i32 = self.cfg, jnp.float32, jnp.int32
        eps, theta, hd = float(c.rms_norm_eps), float(c.rope_theta), int(c.head_dim)
        qh = int(c.num_heads) // (self.tp_size if self.attn_sharded else 1)
        kvh = int(c.num_kv_heads) // (self.tp_size if self.attn_sharded else 1)
        rn = lambda x, w: base_norms.rms_norm(x, w, eps, cast_before_scale=True, jnp=jnp, lax=lax)
        if self.vocab_sharded:
            vl = int(embed_l.shape[0])
            off = lax.axis_index("tp").astype(i32) * i32(vl)
            inr = (tok_l >= off) & (tok_l < off + i32(vl))
            emb = lax.psum(
                jnp.where(inr[:, None], embed_l[jnp.where(inr, tok_l - off, 0)], jnp.zeros((tok_l.shape[0], embed_l.shape[1]), embed_l.dtype)),
                "tp",
            )
        else:
            emb = embed_l[tok_l]
        x = mod_mtp.mtp_fuse_hidden_embed(
            emb, paired_l, enorm, hnorm, eh_proj, eps=eps, embed_first=not c.eh_cat_hidden_first, zero_centered=False, jnp=jnp, lax=lax
        )
        h1 = rn(x, ln1)
        cos, sin = base_rope.rope_cos_sin(pos_l, hd, theta, jnp=jnp)
        q = base_rope.apply_rope(rn((h1 @ qp.T).reshape(tok_l.shape[0], qh, hd), qn), cos, sin, jnp=jnp)
        k = base_rope.apply_rope(rn((h1 @ kp.T).reshape(tok_l.shape[0], kvh, hd), kn), cos, sin, jnp=jnp)
        v = (h1 @ vp.T).reshape(tok_l.shape[0], kvh, hd)
        pt, qpk, sm_s = self.page_size, qh // kvh, float(hd) ** -0.5
        kvp = jnp.arange(max_pg * pt, dtype=i32)
        dp_gather = bool(self.dp_size > 1 and self.dp_ax)
        kv_global = lax.all_gather(kv_pool_l, self.dp_ax, axis=0, tiled=True) if dp_gather else kv_pool_l
        kvu = kv_global.reshape(int(kv_global.shape[0]) * pt, 2 * kvh, hd)
        w_mask = jnp.zeros((int(kvu.shape[0]),), dtype=jnp.bool_)
        chunks = []
        for i in range(len(cu_q_l) - 1):
            lo, hi = int(cu_q_l[i]), int(cu_q_l[i + 1])
            for j in range(lo, hi):
                ok = valid_seq_l[i] & valid_tok_l[j]
                dst_row = jnp.where(
                    ok,
                    pages_l[i, jnp.minimum(pos_l[j] // pt, max_pg - 1)] * pt + (pos_l[j] % pt),
                    i32(kvu.shape[0]),
                )
                kvu = kvu.at[dst_row].set(jnp.concatenate([k[j], v[j]], axis=0).astype(kv_pool_l.dtype), mode="drop")
                w_mask = w_mask.at[dst_row].set(True, mode="drop")
            skv = kvu.reshape(kv_global.shape)[pages_l[i]].reshape(max_pg * pt, 2 * kvh, hd)
            mk = (valid_seq_l[i] & valid_tok_l[lo:hi, None] & (kvp[None, :] <= pos_l[lo:hi, None]) & (kvp[None, :] < kv_ends_l[i]))[:, None, :]
            sc = jnp.einsum("qhd,khd->qhk", q[lo:hi].astype(f32), jnp.repeat(skv[:, :kvh, :], qpk, axis=1).astype(f32)) * f32(sm_s)
            pr, _, sd, _ = _safe_softmax_exp(jnp.where(mk, sc, f32(-jnp.inf)), jnp, keepdims=True)
            out_i = jnp.einsum("qhk,khd->qhd", pr / sd, jnp.repeat(skv[:, kvh:, :], qpk, axis=1).astype(f32)).astype(x.dtype)
            chunks.append(out_i.reshape(hi - lo, qh * hd))
        oo = jnp.concatenate(chunks, axis=0) @ op.T
        x = x + (lax.psum(oo, "tp") if self.attn_sharded else oo)
        h2 = rn(x, ln2)
        mo = (base_norms.silu(h2 @ gp.T, jnp=jnp, lax=lax).astype(h2.dtype) * (h2 @ up.T)) @ dp.T
        hid = rn(x + (lax.psum(mo, "tp") if self.mlp_sharded else mo), fn_w)
        if self.vocab_sharded:
            lg = hid.astype(f32) @ embed_l.T.astype(f32)
            off = lax.axis_index("tp").astype(i32) * i32(int(embed_l.shape[0]))
            lm = jnp.max(lg, axis=-1)
            nid = lax.pmin(jnp.where(lm == lax.pmax(lm, "tp"), jnp.argmax(lg, axis=-1).astype(i32) + off, i32(int(c.vocab_size))), "tp")
        else:
            nid = mod_sampling.greedy_sample_chunked_jax(hid, embed_l)
        if dp_gather:
            w_vals = jnp.where(w_mask[:, None, None], kvu, jnp.zeros_like(kvu)).reshape(kv_global.shape)
            w_hit = w_mask.astype(i32).reshape(int(kv_global.shape[0]), pt)
            loc_vals = lax.psum_scatter(w_vals, self.dp_ax, scatter_dimension=0, tiled=True)
            loc_hit = lax.psum_scatter(w_hit, self.dp_ax, scatter_dimension=0, tiled=True) > 0
            kv_out = jnp.where(loc_hit[:, :, None, None], loc_vals, kv_pool_l)
        else:
            kv_out = kvu.reshape(kv_pool_l.shape)
        return hid, nid, kv_out

    def sample_tokens(
        self, h: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096
    ) -> Any:
        return self.sample_tokens_with_lm_head(
            h, self._sw[0], temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows
        )

    def _compile(self, kind: str, b_b: int, n_or_q: int, max_pg: int) -> Callable[..., Any]:
        key = (kind, mesh_cache_key(self.mesh), int(b_b), int(n_or_q), int(max_pg))
        if key in self._compile_cache:
            return self._compile_cache[key]
        jax, jnp, lax = _jax_triad()
        P = self._P
        b_loc = b_b // max(1, self.dp_size)
        dp1 = P(self.dp_ax) if self.dp_ax else P()
        dp2 = P(self.dp_ax, None) if self.dp_ax else P()
        dp3 = P(self.dp_ax, None, None) if self.dp_ax else P()
        if kind == "propose":
            cu = list(range(b_loc + 1))
            ins: Any = ((dp1, dp1, dp2, dp2, dp1, dp1), self._sw_specs, self._kv_spec)
            outs: Any = (dp3, dp2, self._kv_spec)

            def _body(md: Any, sw: Any, kvl: Any) -> Any:
                t, po, hu, pg, ke, va = md
                hi = lax.bitcast_convert_type(hu, jnp.bfloat16) if hu.dtype == jnp.uint16 else hu.astype(jnp.bfloat16)
                hs = []
                ids = [t]
                for _ in range(int(n_or_q)):
                    ke = ke + 1
                    hn, ni, kvl = self._draft_layer_math(
                        t, po, hi, kvl, sw, cu_q_l=cu, kv_ends_l=ke, pages_l=pg, valid_seq_l=va, valid_tok_l=va, max_pg=max_pg, jnp=jnp, lax=lax
                    )
                    hs.append(hn)
                    ids.append(ni)
                    t, po, hi = ni, po + 1, hn
                return jnp.stack(hs, axis=1), jnp.stack(ids, axis=1), kvl

        else:
            cu = [i * int(n_or_q) for i in range(b_loc + 1)]
            ins = ((dp1, dp1, dp2, dp2, dp1, dp1, dp1, dp1), self._sw_specs, self._kv_spec)
            outs = (dp2, dp1, dp2, self._kv_spec)

            def _body(md: Any, sw: Any, kvl: Any) -> Any:
                t, po, pru, pg, ke, vs, vt, lo = md
                pr = lax.bitcast_convert_type(pru, jnp.bfloat16) if pru.dtype == jnp.uint16 else pru.astype(jnp.bfloat16)
                ho, ids, kvn = self._draft_layer_math(
                    t, po, pr, kvl, sw, cu_q_l=cu, kv_ends_l=ke, pages_l=pg, valid_seq_l=vs, valid_tok_l=vt, max_pg=max_pg, jnp=jnp, lax=lax
                )
                six = jnp.arange(b_loc, dtype=jnp.int32) * jnp.int32(int(n_or_q)) + lo
                return ho, ids[six], ho[six], kvn

        fn = self._layer_exec.get_or_build(
            key, lambda: spmd_mesh.shard_map_compat(jax, _body, mesh=self.mesh, in_specs=ins, out_specs=outs), donate_argnums=(2,)
        )
        self._compile_cache[key] = fn
        return fn

    def _route_dp(
        self,
        bts: Sequence[Sequence[int]],
        *,
        seq_lens: Optional[Sequence[int]] = None,
        q_lens: Optional[Sequence[int]] = None,
    ) -> Tuple[int, List[int], List[List[int]]]:
        norm_bts = [[int(x) for x in r] for r in bts]
        for row in norm_bts:
            for b in row:
                if not 0 <= b < self.num_blocks:
                    raise ValueError(f"MTP draft block id {b} out of range [0, {self.num_blocks})")
        if self.dp_size <= 1:
            return choose_bucket(max(1, len(norm_bts)), self.decode_buckets, align=1), list(range(len(norm_bts))), norm_bts
        ranks = spmd_mesh.resolve_dp_seq_ranks(
            norm_bts, seq_lens, q_lens, self.page_size, self.dp_size, self._kv_ppr,
            num_blocks=self.num_blocks, exc_type=async_chain.PreEnqueueError,
        )
        bb, dst = _pack_dp_ranks(ranks, self.dp_size, self.decode_buckets)
        return bb, dst, norm_bts

    def _dp_run(self, kind: str, tag: Any, bb: int, nq: int, mp: int, arrs: Sequence[Tuple[Any, int]]) -> Any:
        jax = require_worker_jax()
        sh = (
            spmd_mesh.make_sharding(self.mesh, (self.dp_ax,) if self.dp_ax else ()),
            spmd_mesh.make_sharding(self.mesh, (self.dp_ax, None) if self.dp_ax else ()),
        )
        meta = tuple(jax.device_put(a, sh[r - 1]) for a, r in arrs)
        fn = self._compile(kind, bb, nq, mp)
        return self._aot.call(tag, fn, (meta,), self._sw, (self.kv_pool,)) if self._aot else fn(meta, self._sw, self.kv_pool)

    def _pack_rows_dev(self, raw_h: Any, total_rows: int, dst_idx: Sequence[int], src_idx: Sequence[int], sh_2d: Any) -> Any:
        jax, jnp, _ = _jax_triad()
        arr = mod_mtp.flatten_paired_hiddens(raw_h) if type(raw_h) is mod_mtp.DevicePairedHiddens else raw_h
        h_dim = int(arr.shape[-1])
        rep_sh = spmd_mesh.make_sharding(self.mesh, ())
        ck = ("pack", int(total_rows), h_dim, len(dst_idx), arr.dtype)
        fn = self._pack_jits[ck] if ck in self._pack_jits else None
        if fn is None:
            fn = jax.jit(
                lambda a, d_ix, s_ix: jnp.zeros((int(total_rows), h_dim), jnp.bfloat16).at[d_ix].set(a.astype(jnp.bfloat16)[s_ix]),
                out_shardings=sh_2d,
            )
            self._pack_jits[ck] = fn
        return fn(jax.device_put(arr, rep_sh), jax.device_put(jnp.asarray(dst_idx, jnp.int32), rep_sh), jax.device_put(jnp.asarray(src_idx, jnp.int32), rep_sh))

    def _gather_rows_dev(self, arr: Any, dst_idx: Sequence[int], cols: Optional[int] = None) -> Any:
        jax, jnp, _ = _jax_triad()
        rep_sh = spmd_mesh.make_sharding(self.mesh, ())
        ck = ("gather", tuple(int(d) for d in arr.shape), len(dst_idx), cols, arr.dtype)
        fn = self._pack_jits[ck] if ck in self._pack_jits else None
        if fn is None:
            fn = jax.jit((lambda a, d_ix: a[d_ix, : int(cols)]) if cols is not None else (lambda a, d_ix: a[d_ix]), out_shardings=rep_sh)
            self._pack_jits[ck] = fn
        return fn(arr, jax.device_put(jnp.asarray(dst_idx, jnp.int32), rep_sh))

    def _stage_hiddens(self, raw_h: Any, total_rows: int, dst_idx: Sequence[int], src_idx: Sequence[int]) -> Tuple[Any, int]:
        import numpy as np

        if type(raw_h) is mod_mtp.DevicePairedHiddens or pd_wire.is_jax_array(raw_h):
            arr = raw_h.tensor if type(raw_h) is mod_mtp.DevicePairedHiddens else raw_h
            sh_2d = spmd_mesh.make_sharding(self.mesh, (self.dp_ax, None) if self.dp_ax else ())
            return self._pack_rows_dev(raw_h, total_rows, dst_idx, src_idx, sh_2d), int(arr.shape[-1])
        u16 = _wire_u16(raw_h)
        buf = np.zeros((total_rows, int(u16.shape[1])), np.uint16)
        buf[dst_idx] = u16[src_idx]
        return buf, int(u16.shape[1])

    def propose_from_payload(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np

        z, i32, jax = np.zeros, np.int32, _jax_triad()[0]
        st = [int(t) for t in inputs[MTP_INPUT_SEED_TOKENS]]
        nt = int(inputs[MTP_INPUT_NUM_TOKENS])
        kvl = [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]]
        raw_s = inputs[MTP_INPUT_SEED_HIDDENS]
        if nt <= 1:
            is_dev = type(raw_s) is mod_mtp.DevicePairedHiddens or pd_wire.is_jax_array(raw_s)
            h_dim = int((raw_s.tensor if type(raw_s) is mod_mtp.DevicePairedHiddens else raw_s).shape[-1]) if is_dev else int(_wire_u16(raw_s).shape[1])
            return {"draft_tokens": [[t] for t in st], "draft_hiddens": (b"", "bfloat16", [len(st), 0, h_dim]), "kv_lens_after": list(kvl)}
        steps = nt - 1
        bb, dst, lt = self._route_dp([[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]], seq_lens=kvl, q_lens=[steps] * len(kvl))
        mp = max(1, max((len(r) for r in lt), default=1))
        tp, pp, ep = z((bb,), i32), z((bb,), i32), z((bb,), i32)
        vp, pgp = z((bb,), np.bool_), z((bb, mp), i32)
        for i, d in enumerate(dst):
            tp[d], pp[d], ep[d], vp[d] = st[i], kvl[i], kvl[i], True
            pgp[d, : len(lt[i])] = lt[i]
        hu, _ = self._stage_hiddens(raw_s, bb, dst, list(range(len(st))))
        sh, di, self.kv_pool = self._dp_run("propose", ("mtp_prop", bb, steps, mp), bb, steps, mp, ((tp, 1), (pp, 1), (hu, 2), (pgp, 2), (ep, 1), (vp, 1)))
        skip = bool(inputs[MTP_INPUT_SKIP_WIRE_HIDDENS] if MTP_INPUT_SKIP_WIRE_HIDDENS in inputs else False)
        return {
            "draft_tokens": [[int(x) for x in r] for r in jax.device_get(di)[dst, :nt].tolist()],
            "kv_lens_after": [int(kvl[i] + steps) for i in range(len(st))],
            ("wire_hiddens_skipped" if skip else "draft_hiddens"): (True if skip else bf16_wire.encode_bf16_wire(jax.device_get(sh)[dst, :steps])),
        }

    def _run_commit_stage(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Any, int, int, int, List[int], List[int], List[int], Any]:
        import numpy as np

        z, i32 = np.zeros, np.int32
        acc = [[int(t) for t in r] for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]]
        kvl = [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]]
        ql = [len(r) for r in acc]
        bb, dst, lt = self._route_dp([[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]], seq_lens=kvl, q_lens=ql)
        mq = choose_bucket(max(ql, default=1), (1, 2, 4, 8, 16))
        mp = max(1, max((len(r) for r in lt), default=1))
        tp, pp = z((bb * mq,), i32), z((bb * mq,), i32)
        ep, lo = z((bb,), i32), z((bb,), i32)
        vt, vs = z((bb * mq,), np.bool_), z((bb,), np.bool_)
        pgp = z((bb, mp), i32)
        oi = 0
        d_ix: List[int] = []
        s_ix: List[int] = []
        for i, d in enumerate(dst):
            qi, base = ql[i], d * mq
            tp[base : base + qi] = acc[i]
            pp[base : base + qi] = range(kvl[i], kvl[i] + qi)
            vt[base : base + qi] = True
            vs[d], ep[d], lo[d] = True, kvl[i] + qi, max(0, qi - 1)
            pgp[d, : len(lt[i])] = lt[i]
            d_ix.extend(range(base, base + qi))
            s_ix.extend(range(oi, oi + qi))
            oi += qi
        prp, _ = self._stage_hiddens(inputs[MTP_INPUT_PAIRED_HIDDENS], bb * mq, d_ix, s_ix)
        hd, fp, lh, self.kv_pool = self._dp_run(
            "commit", ("mtp_commit", bb, mq, mp), bb, mq, mp, ((tp, 1), (pp, 1), (prp, 2), (pgp, 2), (ep, 1), (vs, 1), (vt, 1), (lo, 1))
        )
        return hd, fp, lh, bb, mq, mp, dst, kvl, ql, pgp

    def commit_from_payload(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np

        jax = _jax_triad()[0]
        hd, fp, lh, _bb, mq, _mp, dst, _kvl, ql, _pgp = self._run_commit_stage(inputs)
        ha = jax.device_get(hd)
        h_cat = np.concatenate([ha[dst[i] * mq : dst[i] * mq + ql[i]] for i in range(len(ql))], axis=0)
        return {
            "hiddens": bf16_wire.encode_bf16_wire(h_cat),
            "hidden_lens": list(ql),
            "first_proposal": [int(x) for x in jax.device_get(fp)[dst].tolist()],
            "last_hidden": bf16_wire.encode_bf16_wire(jax.device_get(lh)[dst]),
        }

    def commit_and_propose_device(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Any, Any, List[int], List[int]]:
        import numpy as np

        z, i32, nt = np.zeros, np.int32, int(inputs[MTP_INPUT_NUM_TOKENS])
        hd, fp, lh, bb, mq, mp, dst, kvl, ql, pgp = self._run_commit_stage(inputs)
        hd_g = self._gather_rows_dev(hd, [dst[i] * mq + j for i in range(len(ql)) for j in range(ql[i])])
        kvl_c = [kvl[i] + ql[i] for i in range(len(ql))]
        steps = max(0, nt - 1)
        if steps == 0:
            return hd_g, self._gather_rows_dev(lh, dst), None, self._gather_rows_dev(fp[:, None], dst, cols=1), kvl_c, ql
        pp_p, ep_p, vp_p = z((bb,), i32), z((bb,), i32), z((bb,), np.bool_)
        for i, d in enumerate(dst):
            pp_p[d], ep_p[d], vp_p[d] = kvl_c[i], kvl_c[i], True
        sh_out, di_out, self.kv_pool = self._dp_run(
            "propose", ("mtp_prop", bb, steps, mp), bb, steps, mp, ((fp, 1), (pp_p, 1), (lh, 2), (pgp, 2), (ep_p, 1), (vp_p, 1))
        )
        return (
            hd_g,
            self._gather_rows_dev(lh, dst),
            self._gather_rows_dev(sh_out, dst, cols=steps),
            self._gather_rows_dev(di_out, dst, cols=nt),
            [kvl_c[i] + steps for i in range(len(ql))],
            ql,
        )

    def round_dispatch(self, inputs: Dict[str, Any]) -> async_chain.SpecDispatchResult:
        hd, lh_g, sh_g, ids_g, kvl_after, ql = self.commit_and_propose_device(inputs)
        rf = async_chain.SpecRoundFuture(
            draft_ids_device=ids_g,
            kv_lens_after=kvl_after,
            hidden_lens=ql,
            hiddens=hd,
            last_hidden=lh_g,
            step_hiddens=sh_g,
            skip_wire_hiddens=bool(inputs[MTP_INPUT_SKIP_WIRE_HIDDENS] if MTP_INPUT_SKIP_WIRE_HIDDENS in inputs else True),
        )
        return async_chain.SpecDispatchResult(round_future=rf, batch=len(ql), num_tokens=int(inputs[MTP_INPUT_NUM_TOKENS]), device_hidden=lh_g)

    def commit_and_propose_from_payload(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        skip = bool(inputs[MTP_INPUT_SKIP_WIRE_HIDDENS] if MTP_INPUT_SKIP_WIRE_HIDDENS in inputs else False)
        return self.round_dispatch({**inputs, MTP_INPUT_SKIP_WIRE_HIDDENS: skip}).round_future.materialize()

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": True,
            "dp_size": self.dp_size,
            "tp_size": self.tp_size,
            "compiled_buckets": len(self._compile_cache),
            "vocab_sharded": self.vocab_sharded,
            "layer_compile": self._layer_exec.stats(),
        }
        if self._aot is not None:
            out["aot_dispatch"] = self._aot.stats()
        return out
