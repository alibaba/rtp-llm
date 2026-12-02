# -*- coding: utf-8 -*-
"""Qwen3.5 MTP draft proposer, GDN request state lifecycle, and prefix-checkpoint helpers."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_SEQ_LENS, MODE_PREFILL,
)
from rtp_llm.tpu.worker.modules.base import linear as mod_linear, norms as mod_norms, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import aot_compile as rt_aot, batch_meta as rt_meta, layer_compile as rt_lc, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import resolve_spmd_plan
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.config import Qwen35Config, rope_cos_sin_device
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import _eval_ffn_layer, _full_attn_block
from rtp_llm.tpu.worker.models.qwen35.pools import GdnStackStates, LazyGdnRow, assemble_from_lazy_rows
from rtp_llm.tpu.worker.models.qwen35.weights import (
    MtpFaceWeights, SpmdDraftKvPool, SpmdStageWeights, build_draft_kv_pool, load_mtp_face_weights,
)

fresh_request_rows = rt_meta.fresh_request_rows
request_row_keys = rt_meta.request_row_keys


class Q35SpmdMtpProposer(mod_mtp.MtpDraftRunnerBase):
    def __init__(self, weights: MtpFaceWeights, pool: SpmdDraftKvPool, mesh: Any, *, ep_size: int = 1) -> None:
        self.w, self.pool, self.cfg, self.mesh = weights, pool, weights.cfg, mesh
        self.ep_size = max(1, int(ep_size))
        self.compiled_propose_buckets: List[Any] = []
        self.compiled_commit_buckets: List[Any] = []
        self._step_jits: Dict[Any, Any] = {}
        self._logit_jit: Any = None
        self._layer_exec = self.layer_exec = rt_lc.CompiledLayerExecutor(label="qwen35_mtp")

    def _w_tuple(self) -> Tuple[Any, ...]:
        return (self.w.embed, self.w.enorm, self.w.hnorm, self.w.fc_t, self.w.layer, self.w.final_norm)

    def _draft_layer_jax(
        self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, bt: Any, kv_pages: Any,
        wt: Tuple[Any, ...], *, is_prefill: bool,
    ) -> Tuple[Any, Any]:
        jax, lax, jnp = w_sb.require_worker_jax()
        emb, enorm, hnorm, fc_t, ld, fn_w = wt
        fused = mod_mtp.mtp_fuse_hidden_embed(
            emb[jnp.asarray(tok_ids, jnp.int32)].astype(jnp.bfloat16),
            jnp.asarray(paired_h, jnp.bfloat16),
            enorm, hnorm, fc_t, eps=self.cfg.rms_norm_eps, embed_first=True, zero_centered=True, jnp=jnp, lax=lax,
        )
        n_tok, n_seq = int(fused.shape[0]), int(bt.shape[0])
        cos, sin = rope_cos_sin_device(
            jnp.asarray(positions, jnp.int32), self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta, jnp,
        )
        xn = mod_norms.zero_centered_rms_norm(fused, ld["ln1"], eps=self.cfg.rms_norm_eps, out_dtype=fused.dtype, jnp=jnp, lax=lax)
        sl_in = (
            jnp.asarray(kv_lens, jnp.int32) - (jnp.asarray(cu_q, jnp.int32)[1:] - jnp.asarray(cu_q, jnp.int32)[:-1])
            if is_prefill else jnp.asarray(kv_lens, jnp.int32)
        )
        attn_o, kv_u = _full_attn_block(
            xn, ld, self.cfg, self.cfg, kv_pages, cos, sin, is_prefill, 0 if is_prefill else n_seq, sl_in,
            jnp.asarray(cu_q, jnp.int32) if is_prefill else None, jnp.asarray(bt, jnp.int32),
            None, n_seq, n_tok, None, 1, None, 1, float(self.cfg.head_dim) ** -0.5, jnp, lax,
        )
        h = fused + attn_o
        out = h + _eval_ffn_layer(
            mod_norms.zero_centered_rms_norm(h, ld["ln2"], eps=self.cfg.rms_norm_eps, out_dtype=h.dtype, jnp=jnp, lax=lax),
            ld, self.cfg.is_moe, self.cfg.num_experts_per_tok, self.cfg.num_experts, None, 1, None, 1, True, jax, jnp, lax,
        )
        return mod_norms.zero_centered_rms_norm(out, fn_w, eps=self.cfg.rms_norm_eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax), kv_u

    def _step_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, kv_lens: Any, bt: Any, kv_pages: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any]:
        import jax.numpy as jnp
        h_out, kv_u = self._draft_layer_jax(tok_ids, positions, paired_h, None, kv_lens, bt, kv_pages, wt, is_prefill=False)
        return h_out.astype(jnp.asarray(paired_h).dtype), kv_u

    def _commit_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, bt: Any, kv_pages: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any]:
        return self._draft_layer_jax(tok_ids, positions, paired_h, cu_q, kv_lens, bt, kv_pages, wt, is_prefill=True)

    def _step(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], tag: str) -> Any:
        import numpy as np
        jax, _, _ = w_sb.require_worker_jax()
        n_tok, n_seq, bt_np = len(token_ids), len(kv_lens), self.pack_block_tables(block_tables)
        all_dec = all((int(cu_q[i + 1]) - int(cu_q[i])) == 1 for i in range(n_seq))
        ph_in = paired_hiddens if mod_mtp._is_jax_array(paired_hiddens) else np.asarray(paired_hiddens, np.float32)
        ck = (tag, n_seq, n_tok, int(bt_np.shape[1]), all_dec)
        if (fn := self._step_jits.get(ck)) is None:
            fn = self._step_jits.setdefault(
                ck,
                rt_aot.step_jit(jax, donate_argnums=(6,))(
                    lambda t, p, ph, cq, kl, bt, kv, wt, _pre=(not all_dec): self._draft_layer_jax(t, p, ph, cq, kl, bt, kv, wt, is_prefill=_pre)
                ),
            )
        out, self.pool.kv_pages = fn(
            np.asarray(list(token_ids), np.int32), np.asarray(list(positions), np.int32), ph_in,
            np.asarray(list(cu_q), np.int32), np.asarray(list(kv_lens), np.int32), bt_np, self.pool.kv_pages, self._w_tuple(),
        )
        bl = self.compiled_propose_buckets if tag == "prop" else self.compiled_commit_buckets
        if (bk := (tag, n_seq, n_tok)) not in bl:
            bl.append(bk)
        return out

    def draft_step_forward(self, tids: Sequence[int], pos: Sequence[int], ph: Any, cu: Sequence[int], kvl: Sequence[int], bt: Sequence[Sequence[int]], step: int) -> Any:
        del step
        return self._step(tids, pos, ph, cu, kvl, bt, "prop")

    def draft_commit_forward(self, tids: Sequence[int], pos: Sequence[int], ph: Any, cu: Sequence[int], kvl: Sequence[int], bt: Sequence[Sequence[int]], de: int) -> Any:
        del de
        return self._step(tids, pos, ph, cu, kvl, bt, "comm")

    def compute_logits(self, h: Any) -> Any:
        if self._logit_jit is None:
            jax, lax, jnp = w_sb.require_worker_jax()
            self._logit_jit = rt_aot.step_jit(jax)(
                lambda x, lm: mod_linear.bf16_dot(jnp.asarray(x, jnp.bfloat16), lm, transpose_rhs=True, out_dtype=jnp.float32, lax=lax, jnp=jnp)
            )
        return self._logit_jit(h, self.w.lm_head)

    def greedy_sample(self, h: Any) -> List[int]:
        return mod_mtp.mtp_greedy_sample_chunked(h, self.w.lm_head)

    def sample_tokens(self, h: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        return self.sample_tokens_with_lm_head(h, self.w.lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)

    def _prepare_commit_inputs(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], jax: Any,
    ) -> Tuple[Any, Any, Any, Any, Any, Any, Any, List[int], List[int], List[int], int]:
        import numpy as np
        flat_t, pos, cu_q, kv_lens, last_i, a_lens = mod_mtp.build_commit_batch_meta(accepted_tokens, draft_kv_lens)
        paired = mod_mtp.flatten_paired_hiddens(paired_hiddens)
        ph_in = mod_mtp.align_array_to_ref(paired, self.pool.kv_pages, jax) if mod_mtp._is_jax_array(paired) else np.asarray(paired, np.float32)
        bt_np = self.pack_block_tables([[int(b) for b in r] for r in block_tables])
        return (
            np.asarray(flat_t, np.int32), ph_in, np.asarray(pos, np.int32), np.asarray(cu_q, np.int32),
            np.asarray(kv_lens, np.int32), np.asarray(last_i, np.int32), bt_np, cu_q, kv_lens, a_lens, len(a_lens),
        )

    def propose(self, tokens: Sequence[int], kv_state: Any, num_tokens: int, return_logits: bool = False) -> mod_mtp.MtpProposalResult:
        import numpy as np
        ks = kv_state if type(kv_state) is mod_mtp.DraftKVState else mod_mtp.DraftKVState(kv_state.block_tables, kv_state.draft_kv_lens, kv_state.seed_hiddens)
        p, batch = int(num_tokens), len(tokens)
        if p < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens!r}")
        tables, base = [[int(b) for b in r] for r in ks.block_tables], [int(x) for x in ks.draft_kv_lens]
        if len(tables) != batch or len(base) != batch or ks.seed_hiddens is None:
            raise ValueError(f"invalid kv_state for batch={batch}")
        sh_in = ks.seed_hiddens if mod_mtp._is_jax_array(ks.seed_hiddens) else np.asarray(ks.seed_hiddens, np.float32)
        bt_np, steps = self.pack_block_tables(tables), p - 1
        ids_out, hid_out, self.pool.kv_pages = mod_mtp.compiled_mtp_propose_steps(
            self._step_body_jax, self.w.lm_head, np.asarray([int(t) for t in tokens], np.int32), sh_in,
            self.pool.kv_pages, np.asarray(base, np.int32), bt_np, steps,
            weights=self._w_tuple(), donate_kv=True, cache_key=("q35_mtp", id(self), batch, int(bt_np.shape[1])),
        )
        if (bk := ("prop", batch, batch)) not in self.compiled_propose_buckets:
            self.compiled_propose_buckets.append(bk)
        step_logits = self.compute_logits(hid_out) if (return_logits and steps > 0) else None
        return mod_mtp.MtpProposalResult(ids_out, hid_out, [base[i] + steps for i in range(batch)], step_logits)

    def commit(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> mod_mtp.MtpCommitResult:
        jax, _, jnp = w_sb.require_worker_jax()
        ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, bt_np, cu_q, _, a_lens, batch = self._prepare_commit_inputs(
            accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax,
        )
        ck = ("commit_g", int(ft_a.shape[0]), batch, int(bt_np.shape[1]))
        if (fn := self._step_jits.get(ck)) is None:
            def _cg(acc_t: Any, p_hid: Any, p_a: Any, c_a: Any, kl_a: Any, l_a: Any, kv_in: Any, tbl_a: Any, lm_w: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any, Any, Any]:
                c_hid, kv_u = self._commit_body_jax(acc_t, p_a, p_hid, c_a, kl_a, tbl_a, kv_in, wt)
                lh = c_hid[jnp.asarray(l_a, jnp.int32)]
                return c_hid, mod_sampling.greedy_sample_chunked_jax(lh, lm_w), lh, kv_u
            fn = self._step_jits.setdefault(ck, rt_aot.step_jit(jax, donate_argnums=(6,))(_cg))
        c_hid, first_t, last_h, self.pool.kv_pages = fn(ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, self.pool.kv_pages, bt_np, self.w.lm_head, self._w_tuple())
        if (bk := ("comm", batch, int(ft_a.shape[0]))) not in self.compiled_commit_buckets:
            self.compiled_commit_buckets.append(bk)
        return mod_mtp.MtpCommitResult(self.split_rows_compiled(c_hid, cu_q), [int(v) for v in jax.device_get(first_t).tolist()], last_h, None, a_lens)

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mod_mtp.MtpRoundResult:
        jax, _, _ = w_sb.require_worker_jax()
        ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, bt_np, cu_q, kv_lens, a_lens, batch = self._prepare_commit_inputs(
            accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax,
        )
        c_hid, first_t, last_h, ids_out, hid_out, self.pool.kv_pages = mod_mtp.compiled_mtp_commit_and_propose(
            self._commit_body_jax, self._step_body_jax, self.w.lm_head,
            ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, self.pool.kv_pages, bt_np, int(num_tokens),
            weights=self._w_tuple(), donate_kv=True,
            cache_key=("q35_mtp_cap", id(self), int(ft_a.shape[0]), batch, int(bt_np.shape[1])),
        )
        if (bk := ("comm", batch, int(ft_a.shape[0]))) not in self.compiled_commit_buckets:
            self.compiled_commit_buckets.append(bk)
        if (bk := ("prop", batch, batch)) not in self.compiled_propose_buckets:
            self.compiled_propose_buckets.append(bk)
        first_list = [] if defer_ids else [int(v) for v in jax.device_get(first_t).tolist()]
        return mod_mtp.MtpRoundResult(
            self.split_rows_compiled(c_hid, cu_q), first_list, last_h, ids_out, hid_out,
            [kv_lens[i] + max(0, int(num_tokens) - 1) for i in range(batch)],
            draft_ids_device=(ids_out if defer_ids else None), hidden_lens=a_lens,
        )


def load_spmd_mtp_proposer(cfg: Qwen35Config, model_path: str, mode_cfg: Any, num_pages: int, page_tokens: int, *, devices: Optional[Sequence[Any]] = None, main_weights: Optional[SpmdStageWeights] = None) -> Q35SpmdMtpProposer:
    del mode_cfg
    jax, _, jnp = w_sb.require_worker_jax()
    devs = [devices[0]] if devices else [jax.devices()[0]]
    mc = resolve_spmd_plan({}, is_moe=cfg.is_moe, supports_pp=True, visible_devices=1).mode
    mesh = rt_mesh.build_stage_mesh(devs, mc.decode_mesh_shape, mc.decode_mesh_axes, pp_size=1, pp_rank=0, ring_order=False)
    return Q35SpmdMtpProposer(load_mtp_face_weights(cfg, model_path, mesh, main_weights), build_draft_kv_pool(cfg, num_pages, page_tokens, mesh, jax, jnp, cfg.num_key_value_heads), mesh)


@dataclass(frozen=True)
class DispatchStep:
    index: int
    layer_kind: str
    is_moe: bool
    mode: str


def hybrid_dispatch_plan(cfg: Qwen35Config, mode: str = MODE_PREFILL) -> Tuple[DispatchStep, ...]:
    return tuple(DispatchStep(i, cfg.layer_kind(i), cfg.is_moe_layer(i), mode) for i in range(cfg.num_hidden_layers))


@dataclass
class RequestStatePlan:
    keys: List[Any]
    fresh_rows: List[int]
    continuing_rows: List[int]
    released_keys: List[Any]


def _clone_arr(x: Any) -> Any:
    if x is None:
        return None
    import numpy as np
    if "jax" in type(x).__module__:
        import jax
        return np.array(jax.device_get(x), copy=True)
    return np.array(x, copy=True)


def clone_row_state(row_or_state: Any, num_layers: Optional[int] = None) -> GdnStackStates:
    nl = int(row_or_state.num_layers if num_layers is None else num_layers)
    out = GdnStackStates.fresh(1, nl)
    cs, rs = row_or_state.conv, row_or_state.recurrent
    out.conv = [_clone_arr(cs[i]) for i in range(nl)]
    out.recurrent = [_clone_arr(rs[i]) for i in range(nl)]
    return out


def plan_sequence_chunks(seq_len: int, q_len: int, page_size: int) -> List[Tuple[int, int, int, int]]:
    ps, cur, rem, out, off = max(1, int(page_size)), int(seq_len), int(q_len), [], 0
    while off < rem:
        take = min(rem - off, ((cur // ps) + 1) * ps - cur)
        out.append((off, off + take, cur, cur + take))
        cur += take
        off += take
    return out


def has_block_boundary_crossing(seq_lens: Sequence[int], cu_q: Sequence[int], page_size: int, *, mode: Any = None) -> bool:
    del mode
    ps = max(1, int(page_size))
    return any(
        ((int(sl) + ql - 1) // ps) > (int(sl) // ps) and (int(sl) + ql) > ((int(sl) // ps) + 1) * ps
        for i, sl in enumerate(seq_lens)
        if (ql := int(cu_q[i + 1]) - int(cu_q[i])) > 1
    )


def _save_completed_page_ckpts(cycle: Any, seq_len0: int, q_len: int, bt: Sequence[int], ps: int, st: Any) -> None:
    if not cycle._reuse_cache or ps <= 0:
        return
    for b_end in range(int(seq_len0) // int(ps) + 1, (int(seq_len0) + int(q_len)) // int(ps) + 1):
        if b_end <= len(bt) and all(int(x) > 0 for x in bt[:b_end]):
            cycle.save_prefix_checkpoint(tuple(int(x) for x in bt[:b_end]), st)


def invalidate_overwritten_blocks(cycle: Any, seq_lens: Sequence[int], cu_q: Sequence[int], block_tables: Sequence[Sequence[int]], page_size: int) -> int:
    if not cycle._reuse_cache:
        return 0
    ps, touched = max(1, int(page_size)), set()
    for i, sl in enumerate(seq_lens):
        if (ql := int(cu_q[i + 1]) - int(cu_q[i])) <= 0:
            continue
        bt = block_tables[i] if i < len(block_tables) else ()
        for bi in range(int(sl) // ps, min((int(sl) + ql - 1) // ps + 1, len(bt))):
            if int(bt[bi]) > 0:
                touched.add(int(bt[bi]))
    return cycle.invalidate_blocks(touched)


def _cbt_linear_row(inputs: Mapping[str, Any], row_idx: int) -> List[int]:
    cbt = inputs.get(INPUT_CACHE_BLOCK_TABLES)
    if type(cbt) is dict and type(cbt.get("linear")) in (list, tuple) and 0 <= row_idx < len(cbt["linear"]) and type(cbt["linear"][row_idx]) in (list, tuple):
        return [int(b) for b in cbt["linear"][row_idx] if b is not None and int(b) >= 0]
    return []


class _RowSlice:
    def __init__(self, st: Any, idx: int, nl: int) -> None:
        self._st, self._idx, self.num_layers = st, int(idx), int(nl)

    @property
    def conv(self) -> List[Any]:
        return [None if self._st.conv[l] is None else self._st.conv[l][self._idx : self._idx + 1] for l in range(self.num_layers)]

    @property
    def recurrent(self) -> List[Any]:
        return [None if self._st.recurrent[l] is None else self._st.recurrent[l][self._idx : self._idx + 1] for l in range(self.num_layers)]


class GdnRequestStateCycle:
    def __init__(
        self, capacity: int, num_layers: int, concat: Any = None, zeros: Any = None, *,
        allow_unseen_decode: bool = False, reuse_cache: bool = False, max_prefix_checkpoints: int = 256,
        page_size: int = 16, gdn_layers: Optional[Sequence[int]] = None,
    ) -> None:
        if type(capacity) is not int or capacity < 1 or type(num_layers) is not int or num_layers < 1:
            raise ValueError(f"capacity={capacity!r} and num_layers={num_layers!r} must be int >= 1")
        self.capacity, self.num_layers, self._concat, self._zeros = int(capacity), int(num_layers), concat, zeros
        self.allow_unseen_decode, self._reuse_cache = bool(allow_unseen_decode), bool(reuse_cache)
        self._max_prefix, self._page_size = max(1, int(max_prefix_checkpoints)), max(1, int(page_size))
        self._gdn_layers: Tuple[int, ...] = tuple(range(self.num_layers)) if gdn_layers is None else tuple(int(l) for l in gdn_layers)
        self._states: OrderedDict[Any, Any] = OrderedDict()
        self._state_kv_len: Dict[Any, int] = {}
        self._prefix_ckpts: OrderedDict[Tuple[int, ...], Any] = OrderedDict()
        self._tail_ckpts: OrderedDict[Tuple[int, int], Any] = OrderedDict()
        self._ckpt_write_epoch, self._block_write_epoch = 0, {}
        self.last_plan: Optional[RequestStatePlan] = None
        self._pending_keys: Optional[List[Any]] = None
        self._blk_to_key: Dict[int, Any] = {}
        self._key_to_blks: Dict[Any, set] = {}
        self._staged_linear: Dict[Tuple[int, int], Any] = {}

    def _bind_linear_block(self, block_id: int, key: Any) -> None:
        b = int(block_id)
        if (prev := self._blk_to_key.get(b)) is not None and prev != key and prev in self._key_to_blks:
            self._key_to_blks[prev].discard(b)
        self._blk_to_key[b] = key
        self._key_to_blks.setdefault(key, set()).add(b)

    def _unbind_key_blocks(self, key: Any) -> None:
        for b in self._key_to_blks.pop(key, ()):
            if self._blk_to_key.get(b) == key:
                self._blk_to_key.pop(b, None)

    def _pop_state(self, key: Any) -> bool:
        self._unbind_key_blocks(key)
        return bool((self._states.pop(key, None) is not None) | (self._state_kv_len.pop(key, None) is not None))

    def row_state(self, key: Any) -> Optional[GdnStackStates]:
        st = self._states.get(key)
        return None if st is None else clone_row_state(st, self.num_layers)

    def _resolve_keys(self, inputs: Mapping[str, Any]) -> Tuple[List[Any], List[List[int]]]:
        n = len(inputs.get(INPUT_SEQ_LENS, ()))
        rids, bkeys = rt_meta.explicit_row_request_ids(inputs), rt_meta.request_row_keys(inputs)
        lin_rows, keys, seen = [_cbt_linear_row(inputs, i) for i in range(n)], [], set()
        for i in range(n):
            if (rid := rids[i] if i < len(rids) else None) is not None:
                if rid in seen:
                    raise RuntimeError(f"duplicate request_id {rid} in batch")
                seen.add(rid)
                k: Any = rt_meta.rid_key(rid)
            else:
                k = bkeys[i] if i < len(bkeys) else None
                if k is None and lin_rows[i]:
                    k = ("lin", lin_rows[i][-1])
            keys.append(k)
        return keys, lin_rows

    def save_prefix_checkpoint(self, block_prefix: Sequence[int], state: Any) -> None:
        bp = tuple(int(x) for x in block_prefix)
        if not self._reuse_cache or not bp or any(p <= 0 for p in bp):
            return
        cloned, tk = clone_row_state(state, self.num_layers), (len(bp), bp[-1])
        if bp in self._prefix_ckpts:
            self._prefix_ckpts.move_to_end(bp)
        self._prefix_ckpts[bp] = cloned
        self._tail_ckpts[tk] = (bp, cloned, self._ckpt_write_epoch)
        self._tail_ckpts.move_to_end(tk)
        while len(self._prefix_ckpts) > self._max_prefix:
            ev, _ = self._prefix_ckpts.popitem(last=False)
            if (cur := self._tail_ckpts.get((len(ev), ev[-1]))) is not None and cur[0] == ev:
                self._tail_ckpts.pop((len(ev), ev[-1]), None)

    def lookup_prefix_checkpoint(self, block_prefix: Sequence[int]) -> Optional[GdnStackStates]:
        bp = tuple(int(x) for x in block_prefix)
        if not self._reuse_cache or not bp:
            return None
        if (hit := self._prefix_ckpts.get(bp)) is not None:
            self._prefix_ckpts.move_to_end(bp)
            return clone_row_state(hit, self.num_layers)
        tk = (len(bp), bp[-1])
        if (te := self._tail_ckpts.get(tk)) is not None and te[0] != bp and not any(self._block_write_epoch.get(b, 0) > te[2] for b in bp):
            self._tail_ckpts.move_to_end(tk)
            return clone_row_state(te[1], self.num_layers)
        return None

    def invalidate_blocks(self, blocks: Sequence[int]) -> int:
        drop = {int(b) for b in blocks if int(b) > 0} if (self._reuse_cache and blocks) else set()
        if not drop:
            return 0
        self._ckpt_write_epoch += 1
        for b in drop:
            self._block_write_epoch[b] = self._ckpt_write_epoch
        for tk in [k for k in self._tail_ckpts if k[1] in drop]:
            self._tail_ckpts.pop(tk, None)
        vic = [bp for bp in self._prefix_ckpts if any(b in drop for b in bp)]
        for bp in vic:
            self._prefix_ckpts.pop(bp, None)
            if (cur := self._tail_ckpts.get((len(bp), bp[-1]))) is not None and cur[0] == bp:
                self._tail_ckpts.pop((len(bp), bp[-1]), None)
        return len(vic)

    def _consume_staged_linear(self, tail: int, row_blks: Sequence[int]) -> Optional[GdnStackStates]:
        if not any((tail, l) in self._staged_linear for l in self._gdn_layers):
            return None
        st = GdnStackStates.fresh(1, self.num_layers)
        for li, l in enumerate(self._gdn_layers):
            if (pair := self._staged_linear.get((tail, l))) is not None:
                st.recurrent[li], st.conv[li] = pair[0][None], pair[1][None]
        for b in set(row_blks) | {tail}:
            for l in self._gdn_layers:
                self._staged_linear.pop((int(b), l), None)
        return st

    def incoming(self, inputs: Mapping[str, Any]) -> Optional[GdnStackStates]:
        seq_lens = list(inputs.get(INPUT_SEQ_LENS, ()))
        if not seq_lens:
            return None
        keys, lin_rows = self._resolve_keys(inputs)
        fresh = set(rt_meta.fresh_request_rows(inputs))
        self._pending_keys, released = list(keys), []
        for idx in fresh:
            if (k := keys[idx]) is not None and self._pop_state(k) and k not in released:
                released.append(k)
        rows, carry, bts = [None] * len(seq_lens), False, inputs.get(INPUT_BLOCK_TABLES, ())
        for i in range(len(seq_lens)):
            if i in fresh:
                continue
            k, sl, lb = keys[i], int(seq_lens[i]), lin_rows[i]
            tail = lb[-1] if lb else None
            if k is None:
                raise RuntimeError(f"row {i} 无请求身份，无法恢复 GDN 状态")
            if tail is not None and (st_s := self._consume_staged_linear(tail, lb)) is not None:
                self._states[k] = st_s
                self._states.move_to_end(k)
                self._state_kv_len[k] = sl
                self._bind_linear_block(tail, k)
                rows[i], carry = st_s, True
                continue
            st, cl = self._states.get(k), self._state_kv_len.get(k)
            if st is None and lb and (bk := next((self._blk_to_key[b] for b in reversed(lb) if b in self._blk_to_key), None)) is not None:
                st, cl = self._states.get(bk), self._state_kv_len.get(bk)
                if st is not None:
                    k = keys[i] = self._pending_keys[i] = bk
            if st is not None and (cl is None or cl == sl):
                self._states.move_to_end(k)
                rows[i], carry = st, True
                continue
            nf, bt = sl // self._page_size, (bts[i] if i < len(bts) else ())
            if self._reuse_cache and sl > 0 and 0 < nf <= len(bt) and (hit := self.lookup_prefix_checkpoint(bt[:nf])) is not None:
                rows[i], carry = hit, True
                continue
            if not self.allow_unseen_decode:
                raise RuntimeError(f"request key {k!r} 不在 store 中" if st is None else f"request key {k!r} kv_len {cl} != {sl} 不在 store")
        self.last_plan = RequestStatePlan(
            keys=keys, fresh_rows=sorted(fresh),
            continuing_rows=[i for i in range(len(seq_lens)) if i not in fresh and keys[i] is not None],
            released_keys=released,
        )
        return None if not carry else assemble_from_lazy_rows(rows, self.num_layers, self._concat, self._zeros)

    def outgoing(self, inputs: Mapping[str, Any], gdn_states: Any) -> List[Any]:
        seq_lens = list(inputs.get(INPUT_SEQ_LENS, ()))
        if gdn_states is None or int(gdn_states.num_seqs) != len(seq_lens):
            raise ValueError(f"gdn_states.num_seqs != len(seq_lens)={len(seq_lens)}")
        keys = self._pending_keys if (self._pending_keys is not None and len(self._pending_keys) == len(seq_lens)) else self._resolve_keys(inputs)[0]
        self._pending_keys, cu_q, evicted = None, inputs.get(INPUT_CU_SEQLENS), []
        is_lp = bool(gdn_states._is_spmd_stacked)
        for i, k in enumerate(keys):
            tail = rt_meta.cache_block_tail(inputs, "linear", i)
            if k is None and tail is not None:
                k = ("lin", tail)
            if k is None:
                continue
            row = LazyGdnRow(gdn_states, i, self.num_layers) if is_lp else _RowSlice(gdn_states, i, self.num_layers)
            if k in self._states:
                self._states.move_to_end(k)
            self._states[k] = row if is_lp else clone_row_state(row, self.num_layers)
            self._state_kv_len[k] = int(seq_lens[i]) + ((int(cu_q[i + 1]) - int(cu_q[i])) if cu_q is not None and i + 1 < len(cu_q) else 1)
            if tail is not None:
                self._bind_linear_block(tail, k)
            while len(self._states) > self.capacity:
                ek, _ = self._states.popitem(last=False)
                self._state_kv_len.pop(ek, None)
                self._unbind_key_blocks(ek)
                evicted.append(ek)
        return evicted

    def release_request(self, request_id: int) -> bool:
        rid = int(request_id)
        ok = self._pop_state(rid)
        return bool((self._pop_state(rt_meta.rid_key(rid)) | ok) if 0 <= rid < (1 << 62) else ok)

    def state_summary(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity, "live_requests": len(self._states), "keys": list(self._states.keys()),
            "reuse_cache": self._reuse_cache,
            **({"prefix_checkpoints": len(self._prefix_ckpts)} if self._reuse_cache else {}),
        }
