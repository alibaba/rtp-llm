# -*- coding: utf-8 -*-
"""Qwen3.5 MTP draft proposer, GDN request state lifecycle, and prefix-checkpoint helpers."""
from __future__ import annotations
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS, MODE_PREFILL, WorkerRequestError,
)
from rtp_llm.tpu.worker.modules.base import linear as mod_linear, norms as mod_norms, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import aot_compile as rt_aot, batch_meta as rt_meta, layer_compile as rt_lc, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import resolve_spmd_plan
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.config import Qwen35Config, _m, rope_cos_sin_device
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import _eval_ffn_layer, _full_attn_block
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnStackStates, LazyGdnIncoming, LazyGdnRow, _PoolSlotView, _cached_row_slice_fn, _strip_axis0_sharding, read_gdn_pool_slots_host,
)
from rtp_llm.tpu.worker.models.qwen35.weights import (
    MtpFaceWeights, SpmdDraftKvPool, SpmdStageWeights, build_draft_kv_pool, load_mtp_face_weights,
)

fresh_request_rows = rt_meta.fresh_request_rows
request_row_keys = rt_meta.request_row_keys


def _pick_mtp_bucket(val: int, buckets: Sequence[int]) -> int:
    for b in sorted(int(x) for x in buckets if int(x) > 0):
        if b >= val:
            return b
    p = 1
    while p < val:
        p <<= 1
    return p


class Q35SpmdMtpProposer(mod_mtp.MtpDraftRunnerBase):
    def __init__(self, weights: MtpFaceWeights, pool: SpmdDraftKvPool, mesh: Any, *, ep_size: int = 1, pool_lock: Any = None) -> None:
        self.w, self.pool, self.cfg, self.mesh = weights, pool, weights.cfg, mesh
        self.ep_size = max(1, int(ep_size))
        self.compiled_propose_buckets, self.compiled_commit_buckets = [], []
        self._step_jits, self._logit_jit = {}, None
        self._layer_exec = self.layer_exec = rt_lc.CompiledLayerExecutor(label="qwen35_mtp")
        self._batch_buckets: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
        self._tok_buckets: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
        self._pool_lock: Any = threading.RLock() if pool_lock is None else pool_lock
        kv = pool.kv_pages if pool is not None else None
        devs = tuple(kv.devices()) if (kv is not None and mod_mtp._is_jax_array(kv)) else (tuple(mesh.devices.flat) if (mesh is not None and "devices" in dir(mesh)) else ())
        self._kv_ref_devs, self._primary_dev_cached = devs, (devs[0] if devs else None)
        self._kv_ref_sharding = kv.sharding if (kv is not None and mod_mtp._is_jax_array(kv) and "sharding" in dir(kv)) else None
        npages = max(1, int(pool.num_pages))
        self._pps_buckets: Tuple[int, ...] = tuple(sorted({min(npages, p) for p in (8, 32, 128, npages) if p > 0})) or (npages,)

    def _lock(self) -> Any:
        lk = self._pool_lock if "_pool_lock" in dir(self) else None
        return lk if lk is not None else nullcontext()

    def _w_tuple(self) -> Tuple[Any, ...]:
        return (self.w.embed, self.w.enorm, self.w.hnorm, self.w.fc_t, self.w.layer, self.w.final_norm)

    def _draft_layer_jax(
        self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, bt: Any, kv_pages: Any,
        wt: Tuple[Any, ...], *, is_prefill: bool,
    ) -> Tuple[Any, Any]:
        jax, lax, jnp = w_sb.require_worker_jax()
        emb, enorm, hnorm, fc_t, ld, fn_w = wt
        fused = mod_mtp.mtp_fuse_hidden_embed(
            emb[jnp.asarray(tok_ids, jnp.int32)].astype(jnp.bfloat16), jnp.asarray(paired_h, jnp.bfloat16),
            enorm, hnorm, fc_t, eps=self.cfg.rms_norm_eps, embed_first=True, zero_centered=True, jnp=jnp, lax=lax,
        )
        n_tok, n_seq = int(fused.shape[0]), int(bt.shape[0])
        cos, sin = rope_cos_sin_device(jnp.asarray(positions, jnp.int32), self.cfg.head_dim, self.cfg.partial_rotary_factor, self.cfg.rope_theta, jnp)
        xn = mod_norms.zero_centered_rms_norm(fused, ld.ln1, eps=self.cfg.rms_norm_eps, out_dtype=fused.dtype, jnp=jnp, lax=lax)
        sl_in = (jnp.asarray(kv_lens, jnp.int32) - (jnp.asarray(cu_q, jnp.int32)[1:] - jnp.asarray(cu_q, jnp.int32)[:-1])) if is_prefill else jnp.asarray(kv_lens, jnp.int32)
        attn_o, kv_u = _full_attn_block(
            xn, ld, self.cfg, self.cfg, kv_pages, cos, sin, is_prefill, 0 if is_prefill else n_seq, sl_in,
            jnp.asarray(cu_q, jnp.int32) if is_prefill else None, jnp.asarray(bt, jnp.int32),
            None, n_seq, n_tok, None, 1, None, 1, float(self.cfg.head_dim) ** -0.5, jnp, lax,
        )
        h = fused + attn_o
        out = h + _eval_ffn_layer(
            mod_norms.zero_centered_rms_norm(h, ld.ln2, eps=self.cfg.rms_norm_eps, out_dtype=h.dtype, jnp=jnp, lax=lax),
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
        if (fn := _m(self._step_jits, ck)) is None:
            fn = self._step_jits.setdefault(ck, rt_aot.step_jit(jax, donate_argnums=(6,))(
                lambda t, p, ph, cq, kl, bt, kv, wt, _pre=(not all_dec): self._draft_layer_jax(t, p, ph, cq, kl, bt, kv, wt, is_prefill=_pre)
            ))
        with self._lock():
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

    def _primary_dev(self) -> Any:
        if "_primary_dev_cached" in dir(self) and self._primary_dev_cached is not None:
            return self._primary_dev_cached
        return next(iter(self.pool.kv_pages.devices()))

    def _align_arr(self, arr: Any, jax: Any) -> Any:
        if not mod_mtp._is_jax_array(arr):
            return arr
        if "_kv_ref_devs" in dir(self) and self._kv_ref_devs:
            if len(self._kv_ref_devs) != 1:
                return arr
            d0 = self._kv_ref_devs[0]
            a_devs = tuple(arr.devices())
            if len(a_devs) == 1 and a_devs[0] == d0:
                return arr
            shards = arr.addressable_shards
            if shards and tuple(int(d) for d in shards[0].data.shape) == tuple(int(d) for d in arr.shape):
                hit = next((s.data for s in shards if s.device == d0), shards[0].data)
                return hit if hit.device == d0 else jax.device_put(hit, d0)
            return jax.device_put(arr, d0)
        return mod_mtp.align_array_to_ref(arr, self.pool.kv_pages, jax)

    def _gather_pad_2d(self, arr: Any, rows: Optional[Sequence[int]], n_real: int, t_pad: int, jax: Any) -> Any:
        import numpy as np
        _, _, jnp = w_sb.require_worker_jax()
        aligned = self._align_arr(arr, jax)
        src_n, h_dim = int(aligned.shape[0]), int(aligned.shape[1])
        idx_list = list(range(n_real)) if rows is None else [int(r) for r in rows[:n_real]]
        if rows is None and src_n == t_pad == n_real:
            return aligned
        idx_np = np.zeros((t_pad,), dtype=np.int32)
        msk_np = np.zeros((t_pad,), dtype=np.bool_)
        idx_np[:n_real] = idx_list
        msk_np[:n_real] = True
        ck = ("gp2d", src_n, h_dim, str(aligned.dtype), t_pad)
        if (fn := _m(self._step_jits, ck)) is None:
            fn = self._step_jits.setdefault(ck, rt_aot.step_jit(jax)(lambda a, ix, mk: jnp.where(mk[:, None], a[ix], jnp.zeros((1, h_dim), a.dtype))))
        d0 = self._primary_dev()
        return fn(aligned, jax.device_put(idx_np, d0), jax.device_put(msk_np, d0))

    def _slice_batch_arr(self, jax: Any, arr: Any, n: int) -> Any:
        return arr if int(arr.shape[0]) == n else mod_sampling._slice_rows(jax, arr, n)

    def _pack_bt_padded(self, block_tables: Sequence[Sequence[int]], b_pad: int, pps_pad: int) -> Any:
        import numpy as np
        out = np.full((b_pad, pps_pad), -1, dtype=np.int32)
        for i, row in enumerate(block_tables):
            cols = [int(b) for b in row[:pps_pad]]
            out[i, :pps_pad] = cols + [0] * (pps_pad - len(cols))
        return out

    def _prepare_commit_inputs(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], jax: Any,
    ) -> Tuple[Any, Any, Any, Any, Any, Any, Any, List[int], List[int], List[int], int, int, int, int]:
        import numpy as np
        flat_t, pos, cu_q, kv_lens, last_i, a_lens = mod_mtp.build_commit_batch_meta(accepted_tokens, draft_kv_lens)
        batch, sum_real = len(a_lens), len(flat_t)
        b_pad, t_pad = _pick_mtp_bucket(batch, self._batch_buckets), _pick_mtp_bucket(max(sum_real, _pick_mtp_bucket(batch, self._batch_buckets)), self._tok_buckets)
        pps_pad = _pick_mtp_bucket(max(1, max((len(r) for r in block_tables), default=1)), self._pps_buckets)
        if type(paired_hiddens) is mod_mtp.DevicePairedHiddens:
            ph_in = self._gather_pad_2d(paired_hiddens.tensor, paired_hiddens.rows, sum_real, t_pad, jax)
        elif mod_mtp._is_jax_array(paired_hiddens):
            ph_in = self._gather_pad_2d(paired_hiddens, None, sum_real, t_pad, jax)
        else:
            _, _, jnp = w_sb.require_worker_jax()
            paired = np.asarray(mod_mtp.flatten_paired_hiddens(paired_hiddens), np.float32)
            ph_pad = np.zeros((t_pad, int(paired.shape[1])), dtype=np.float32)
            ph_pad[:sum_real] = paired[:sum_real]
            ph_in = jax.device_put(ph_pad.astype(jnp.bfloat16.dtype), self._primary_dev())
        ft_pad, pos_pad = np.zeros((t_pad,), dtype=np.int32), np.zeros((t_pad,), dtype=np.int32)
        ft_pad[:sum_real], pos_pad[:sum_real] = flat_t, pos
        cu_pad, kvl_pad, li_pad = list(cu_q) + [sum_real] * (b_pad - batch), list(kv_lens) + [0] * (b_pad - batch), list(last_i) + [0] * (b_pad - batch)
        return (
            ft_pad, ph_in, pos_pad, np.asarray(cu_pad, np.int32), np.asarray(kvl_pad, np.int32), np.asarray(li_pad, np.int32),
            self._pack_bt_padded(block_tables, b_pad, pps_pad), cu_q, kv_lens, a_lens, batch, b_pad, t_pad, sum_real,
        )

    def propose(self, tokens: Sequence[int], kv_state: Any, num_tokens: int, return_logits: bool = False) -> mod_mtp.MtpProposalResult:
        import numpy as np
        jax, _, _ = w_sb.require_worker_jax()
        ks = kv_state if type(kv_state) is mod_mtp.DraftKVState else mod_mtp.DraftKVState(kv_state.block_tables, kv_state.draft_kv_lens, kv_state.seed_hiddens)
        p, batch = int(num_tokens), len(tokens)
        if p < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens!r}")
        tables, base = [[int(b) for b in r] for r in ks.block_tables], [int(x) for x in ks.draft_kv_lens]
        if len(tables) != batch or len(base) != batch or ks.seed_hiddens is None:
            raise ValueError(f"invalid kv_state for batch={batch}")
        b_pad = _pick_mtp_bucket(batch, self._batch_buckets)
        pps_pad = _pick_mtp_bucket(max(1, max((len(r) for r in tables), default=1)), self._pps_buckets)
        tok_pad = np.zeros((b_pad,), np.int32)
        tok_pad[:batch] = [int(t) for t in tokens]
        base_pad = np.zeros((b_pad,), np.int32)
        base_pad[:batch] = base
        bt_np, steps = self._pack_bt_padded(tables, b_pad, pps_pad), p - 1
        with self._lock():
            if mod_mtp._is_jax_array(ks.seed_hiddens):
                sh_in = self._gather_pad_2d(ks.seed_hiddens, None, batch, b_pad, jax)
            else:
                sh_raw = np.asarray(ks.seed_hiddens, np.float32)
                sh_in = np.zeros((b_pad, int(sh_raw.shape[1])), np.float32)
                sh_in[:batch] = sh_raw[:batch]
            ids_out, hid_out, self.pool.kv_pages = mod_mtp.compiled_mtp_propose_steps(
                self._step_body_jax, self.w.lm_head, tok_pad, sh_in, self.pool.kv_pages, base_pad, bt_np, steps,
                weights=self._w_tuple(), donate_kv=True, cache_key=("q35_mtp", id(self), b_pad, pps_pad),
            )
            if (bk := ("prop", b_pad, b_pad)) not in self.compiled_propose_buckets:
                self.compiled_propose_buckets.append(bk)
        ids_b, hid_b = self._slice_batch_arr(jax, ids_out, batch), self._slice_batch_arr(jax, hid_out, batch)
        step_logits = self.compute_logits(hid_b) if (return_logits and steps > 0) else None
        return mod_mtp.MtpProposalResult(ids_b, hid_b, [base[i] + steps for i in range(batch)], step_logits)

    def commit(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], *, mm_features: Any = None, mm_feature_locs: Any = None, last_only_rows: bool = False,
    ) -> mod_mtp.MtpCommitResult:
        if mm_features is not None or (mm_feature_locs is not None and len(mm_feature_locs) > 0):
            raise WorkerRequestError("Qwen3.5 MTP draft commit does not support multimodal features")
        import numpy as np
        jax, _, jnp = w_sb.require_worker_jax()
        with self._lock():
            ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, bt_np, cu_q, _, a_lens, batch, b_pad, t_pad, sum_real = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
            ck = ("commit_g", t_pad, b_pad, int(bt_np.shape[1]), str(ph_in.dtype))
            if (fn := _m(self._step_jits, ck)) is None:
                def _cg(acc_t: Any, p_hid: Any, p_a: Any, c_a: Any, kl_a: Any, l_a: Any, kv_in: Any, tbl_a: Any, lm_w: Any, wt: Tuple[Any, ...]) -> Tuple[Any, Any, Any, Any]:
                    c_hid, kv_u = self._commit_body_jax(acc_t, p_a, p_hid, c_a, kl_a, tbl_a, kv_in, wt)
                    lh = c_hid[jnp.asarray(l_a, jnp.int32)]
                    return c_hid, mod_sampling.greedy_sample_chunked_jax(lh, lm_w), lh, kv_u
                fn = self._step_jits.setdefault(ck, rt_aot.step_jit(jax, donate_argnums=(6,))(_cg))
            c_hid, first_t, last_h, self.pool.kv_pages = fn(ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, self.pool.kv_pages, bt_np, self.w.lm_head, self._w_tuple())
            if (bk := ("comm", b_pad, t_pad)) not in self.compiled_commit_buckets:
                self.compiled_commit_buckets.append(bk)
        ft_list = [int(v) for v in np.asarray(jax.device_get(first_t)).tolist()[:batch]]
        lh_host = np.ascontiguousarray(np.asarray(rt_mesh.to_host_np(jax, last_h))[:batch])
        if last_only_rows:
            h_rows = [np.ascontiguousarray(lh_host[i : i + 1]) for i in range(batch)]
        else:
            c_host = np.asarray(rt_mesh.to_host_np(jax, c_hid))[:sum_real]
            h_rows = [np.ascontiguousarray(c_host[cu_q[i] : cu_q[i + 1]]) for i in range(batch)]
        return mod_mtp.MtpCommitResult(h_rows, ft_list, lh_host, None, a_lens)

    def prewarm_commit(self, *, batch_buckets: Sequence[int], tok_buckets: Sequence[int], src_row_buckets: Sequence[int] = ()) -> None:
        import numpy as np
        jax, _, jnp = w_sb.require_worker_jax()
        bks = tuple(sorted({int(b) for b in batch_buckets if int(b) > 0} or {1}))
        tks = tuple(sorted({int(t) for t in tok_buckets if int(t) > 0} or {128}))
        npages = max(1, int(self.pool.num_pages))
        self._batch_buckets, self._tok_buckets, self._pps_buckets = bks, tks, (npages,)
        d0, h_dim = self._primary_dev(), int(self.cfg.hidden_size)
        for sb in sorted({int(s) for s in (*src_row_buckets, *bks, *tks) if int(s) > 0}):
            dummy_s = jax.device_put(jnp.zeros((sb, h_dim), jnp.bfloat16), d0)
            for tk in tks:
                if tk <= sb:
                    self._gather_pad_2d(dummy_s, [0], min(1, sb), tk, jax)
        max_pre_tok = max(src_row_buckets) if src_row_buckets else max(tks)
        for bp in bks:
            bt_d = np.zeros((bp, npages), dtype=np.int32)
            for tk in tks:
                if tk < bp or (bp > 4 and tk > max_pre_tok):
                    continue
                ph_d = jax.device_put(jnp.zeros((tk, h_dim), jnp.bfloat16), d0)
                qb, rem = divmod(tk, bp)
                _ = self.commit([[0] * (qb + (1 if i < rem else 0)) for i in range(bp)], ph_d, bt_d.tolist(), [0] * bp)

    def commit_and_propose(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]],
        draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False,
        mm_features: Any = None, mm_feature_locs: Any = None,
    ) -> mod_mtp.MtpRoundResult:
        if mm_features is not None or (mm_feature_locs is not None and len(mm_feature_locs) > 0):
            raise WorkerRequestError("Qwen3.5 MTP draft commit_and_propose does not support multimodal features")
        jax, _, _ = w_sb.require_worker_jax()
        with self._lock():
            ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, bt_np, cu_q, kv_lens, a_lens, batch, b_pad, t_pad, sum_real = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
            c_hid, first_t, last_h, ids_out, hid_out, self.pool.kv_pages = mod_mtp.compiled_mtp_commit_and_propose(
                self._commit_body_jax, self._step_body_jax, self.w.lm_head, ft_a, ph_in, pos_a, cu_a, kvl_a, li_a, self.pool.kv_pages, bt_np, int(num_tokens),
                weights=self._w_tuple(), donate_kv=True, cache_key=("q35_mtp_cap", id(self), t_pad, b_pad, int(bt_np.shape[1]), str(ph_in.dtype)),
            )
            if (bk := ("comm", b_pad, t_pad)) not in self.compiled_commit_buckets:
                self.compiled_commit_buckets.append(bk)
            if (bk := ("prop", b_pad, b_pad)) not in self.compiled_propose_buckets:
                self.compiled_propose_buckets.append(bk)
        if defer_ids:
            ids_b, hid_b, last_b = ids_out, hid_out, last_h
            h_res, first_list = [], []
        else:
            ids_b, hid_b, last_b = self._slice_batch_arr(jax, ids_out, batch), self._slice_batch_arr(jax, hid_out, batch), self._slice_batch_arr(jax, last_h, batch)
            h_res = self.split_rows_compiled(self._slice_batch_arr(jax, c_hid, sum_real), cu_q)
            first_list = [int(v) for v in jax.device_get(self._slice_batch_arr(jax, first_t, batch)).tolist()]
        return mod_mtp.MtpRoundResult(
            h_res, first_list, last_b, ids_b, hid_b, [kv_lens[i] + max(0, int(num_tokens) - 1) for i in range(batch)],
            draft_ids_device=(ids_b if defer_ids else None), hidden_lens=a_lens,
        )

    def prewarm(self, *, batch_buckets: Sequence[int], num_tokens: int, src_row_buckets: Sequence[int] = (), pps_hint: int = 8) -> None:
        import numpy as np
        jax, _, jnp = w_sb.require_worker_jax()
        n_tok = max(2, int(num_tokens))
        max_acc = n_tok + 1
        bks = tuple(sorted({int(b) for b in batch_buckets if int(b) > 0} or {1}))
        tks_s = {1} | set(bks) | {b * n_tok for b in bks} | {b * max_acc for b in bks}
        if n_tok == 4:
            tks_s |= {b * 4 for b in bks}
        tks = tuple(sorted(tks_s))
        npages = max(1, int(self.pool.num_pages))
        pps_bks = tuple(sorted({min(npages, max(1, int(pps_hint))), npages}))
        self._batch_buckets, self._tok_buckets, self._pps_buckets = bks, tks, pps_bks
        d0, h_dim = self._primary_dev(), int(self.cfg.hidden_size)
        src_bks = tuple(sorted({int(s) for s in (1, *src_row_buckets, *bks, *(b * 2 for b in bks), *(b * 3 for b in bks)) if int(s) > 0}))
        commit_tks = tuple(tk for tk in tks if any(bp <= tk <= bp * max_acc for bp in bks))
        for sb in src_bks:
            dummy_s = jax.device_put(jnp.zeros((sb, h_dim), jnp.bfloat16), d0)
            for tk in commit_tks:
                if sb <= tk or sb in src_row_buckets or sb in bks:
                    self._gather_pad_2d(dummy_s, [0], min(1, sb), tk, jax)
        for pps_p in pps_bks:
            for bp in bks:
                bt_d = np.full((bp, pps_p), -1, dtype=np.int32)
                bt_d[:, 0] = 0
                seed_d = jax.device_put(jnp.zeros((bp, h_dim), jnp.bfloat16), d0)
                for nt_p in (1, n_tok):
                    _ = self.propose([0] * bp, mod_mtp.DraftKVState(bt_d.tolist(), [0] * bp, seed_d), nt_p)
                for tk in tks:
                    if not (bp <= tk <= bp * max_acc):
                        continue
                    ph_d = jax.device_put(jnp.zeros((tk, h_dim), jnp.bfloat16), d0)
                    qb, rem = divmod(tk, bp)
                    acc_d = [[0] * (qb + (1 if i < rem else 0)) for i in range(bp)]
                    for nt_c in ((1, n_tok) if 1 != n_tok else (n_tok,)):
                        res = self.commit_and_propose(acc_d, ph_d, bt_d.tolist(), [0] * bp, nt_c, defer_ids=True)
                        del res


def load_spmd_mtp_proposer(cfg: Qwen35Config, model_path: str, mode_cfg: Any, num_pages: int, page_tokens: int, *, devices: Optional[Sequence[Any]] = None, main_weights: Optional[SpmdStageWeights] = None, pool_lock: Any = None) -> Q35SpmdMtpProposer:
    del mode_cfg
    jax, _, jnp = w_sb.require_worker_jax()
    devs = [devices[0]] if devices else [jax.devices()[0]]
    mc = resolve_spmd_plan({}, is_moe=cfg.is_moe, supports_pp=True, visible_devices=1).mode
    mesh = rt_mesh.build_stage_mesh(devs, mc.decode_mesh_shape, mc.decode_mesh_axes, pp_size=1, pp_rank=0, ring_order=False)
    return Q35SpmdMtpProposer(load_mtp_face_weights(cfg, model_path, mesh, main_weights), build_draft_kv_pool(cfg, num_pages, page_tokens, mesh, jax, jnp, cfg.num_key_value_heads), mesh, pool_lock=pool_lock)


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


def _save_completed_page_ckpts(cycle: Any, seq_len0: int, q_len: int, bt: Sequence[int], ps: int, st: Any, *, linear_bt: Optional[Sequence[Optional[int]]] = None) -> None:
    if not cycle._reuse_cache or ps <= 0:
        return
    end_kv = int(seq_len0) + int(q_len)
    if end_kv <= 0 or end_kv % int(ps) != 0:
        return
    b_end = end_kv // int(ps)
    if b_end > int(seq_len0) // int(ps) and b_end <= len(bt) and all(int(x) > 0 for x in bt[:b_end]):
        cycle.save_prefix_checkpoint(tuple(int(x) for x in bt[:b_end]), st)
        if linear_bt is not None and (b_end - 1) < len(linear_bt) and (lb := linear_bt[b_end - 1]) is not None and int(lb) >= 0:
            cycle.save_linear_checkpoint(int(lb), end_kv, st)


def invalidate_overwritten_blocks(
    cycle: Any, seq_lens: Sequence[int], cu_q: Sequence[int], block_tables: Sequence[Sequence[int]], page_size: int,
    *, linear_block_tables: Optional[Sequence[Sequence[Optional[int]]]] = None,
) -> int:
    if not cycle._reuse_cache:
        return 0
    ps, touched, lin_touched = max(1, int(page_size)), set(), set()
    for i, sl in enumerate(seq_lens):
        if (ql := int(cu_q[i + 1]) - int(cu_q[i])) <= 0:
            continue
        bt = block_tables[i] if i < len(block_tables) else ()
        for bi in range(int(sl) // ps, min((int(sl) + ql - 1) // ps + 1, len(bt))):
            if int(bt[bi]) > 0:
                touched.add(int(bt[bi]))
        if linear_block_tables is not None and i < len(linear_block_tables):
            lbt = linear_block_tables[i]
            l_start = int(sl) // ps if (int(sl) % ps == 0) else (int(sl) // ps + 1)
            for bi in range(l_start, min((int(sl) + ql - 1) // ps + 1, len(lbt))):
                if lbt[bi] is not None and int(lbt[bi]) > 0:
                    lin_touched.add(int(lbt[bi]))
    return cycle.invalidate_blocks(touched, linear_blocks=lin_touched)


def _cbt_linear_raw_row(inputs: Mapping[str, Any], row_idx: int, *, page_size: Optional[int] = None) -> List[Optional[int]]:
    cbt = _m(inputs, INPUT_CACHE_BLOCK_TABLES)
    if type(cbt) is dict and type(_m(cbt, "linear")) in (list, tuple) and 0 <= row_idx < len(cbt["linear"]) and type(cbt["linear"][row_idx]) in (list, tuple):
        row = cbt["linear"][row_idx]
        eff_n = rt_meta.cache_block_valid_count(inputs, int(row_idx), page_size)
        if eff_n is not None:
            return [(None if (b is None or int(b) < 0) else int(b)) for b in row[:eff_n]]
        return [(None if (b is None or int(b) <= 0) else int(b)) for b in row]
    return []


def _cbt_linear_row(inputs: Mapping[str, Any], row_idx: int, *, page_size: Optional[int] = None) -> List[int]:
    return [int(b) for b in _cbt_linear_raw_row(inputs, row_idx, page_size=page_size) if b is not None]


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
        page_size: int = 16, gdn_layers: Optional[Sequence[int]] = None, offload_to_host: bool = False,
    ) -> None:
        if type(capacity) is not int or capacity < 1 or type(num_layers) is not int or num_layers < 0:
            raise ValueError(f"capacity={capacity!r} (>= 1) and num_layers={num_layers!r} (>= 0) must be int")
        self.capacity, self.num_layers, self._concat, self._zeros = int(capacity), int(num_layers), concat, zeros
        self.allow_unseen_decode, self._reuse_cache = bool(allow_unseen_decode), bool(reuse_cache)
        self._max_prefix, self._page_size = max(1, int(max_prefix_checkpoints)), max(1, int(page_size))
        self._gdn_layers: Tuple[int, ...] = tuple(range(self.num_layers)) if gdn_layers is None else tuple(int(l) for l in gdn_layers)
        self._offload_to_host: bool = bool(offload_to_host)
        self._states: OrderedDict[Any, Any] = OrderedDict()
        self._state_kv_len: Dict[Any, int] = {}
        self._prefix_ckpts: OrderedDict[Tuple[int, ...], Any] = OrderedDict()
        self._linear_ckpts: OrderedDict[int, Tuple[int, GdnStackStates]] = OrderedDict()
        self._max_linear_ckpts = max(self._max_prefix, self.capacity, 512)
        self._tail_ckpts: OrderedDict[Tuple[int, int], Any] = OrderedDict()
        self._ckpt_write_epoch, self._block_write_epoch = 0, {}
        self.last_plan: Optional[RequestStatePlan] = None
        self._pending_keys: Optional[List[Any]] = None
        self._blk_to_key: Dict[int, Any] = {}
        self._key_to_blks: Dict[Any, set] = {}
        self._staged_linear: Dict[Tuple[int, int], Any] = {}
        self._active_linear_blocks: set = set()
        self._gdn_pool, self._resident_slots, self._slot_to_key = None, {}, {}
        self._pool_kv_len: Dict[Any, int] = {}
        self._verify_windows: Dict[Any, Tuple[int, int]] = {}
        self._last_decode_rows: List[Tuple[Any, bool, int, Any]] = []

    def _bind_linear_block(self, block_id: int, key: Any) -> None:
        b = int(block_id)
        if (prev := _m(self._blk_to_key, b)) is not None and prev != key and prev in self._key_to_blks:
            self._key_to_blks[prev].discard(b)
        self._blk_to_key[b] = key
        self._key_to_blks.setdefault(key, set()).add(b)

    def _unbind_key_blocks(self, key: Any) -> None:
        for b in self._key_to_blks.pop(key, ()):
            if _m(self._blk_to_key, b) == key:
                self._blk_to_key.pop(b, None)

    def _release_gdn_slot(self, key: Any) -> None:
        self._verify_windows.pop(key, None)
        self._pool_kv_len.pop(key, None)
        if (sl := self._resident_slots.pop(key, None)) is not None:
            self._slot_to_key.pop(int(sl), None)

    def _read_pool_layer_slice(self, key: Any, li: int, kind: str) -> Any:
        pool, slot = self._gdn_pool, self._resident_slots[key]
        jax, _, jnp = w_sb.require_worker_jax()
        arr = (pool.conv if kind == "c" else pool.rec)[li]
        sh = arr.sharding if "sharding" in dir(arr) else None
        return _cached_row_slice_fn(jax, tuple(int(d) for d in arr.shape), arr.dtype, _strip_axis0_sharding(sh))(arr, jnp.int32(slot))

    def _materialize_slot_host(self, slot: int) -> GdnStackStates:
        jax, _, jnp = w_sb.require_worker_jax()
        pool = self._gdn_pool
        mesh = pool.conv[0].sharding.mesh if (pool.conv and "sharding" in dir(pool.conv[0]) and "mesh" in dir(pool.conv[0].sharding)) else None
        c_h, r_h = read_gdn_pool_slots_host(pool, [int(slot)], mesh, jax, jnp)
        st = GdnStackStates.fresh(1, self.num_layers)
        if c_h is not None:
            st.conv = [c_h[0, li : li + 1] for li in range(self.num_layers)]
        if r_h is not None:
            st.recurrent = [r_h[0, li : li + 1] for li in range(self.num_layers)]
        return st

    def _pop_state(self, key: Any, *, drop_active: bool = False) -> bool:
        if drop_active:
            for b in _m(self._key_to_blks, key, ()):
                self._active_linear_blocks.discard(int(b))
        self._unbind_key_blocks(key)
        self._release_gdn_slot(key)
        return bool((self._states.pop(key, None) is not None) | (self._state_kv_len.pop(key, None) is not None))

    def row_state(self, key: Any) -> Optional[GdnStackStates]:
        st = _m(self._states, key)
        return None if st is None else clone_row_state(st, self.num_layers)

    def _resolve_keys(self, inputs: Mapping[str, Any]) -> Tuple[List[Any], List[List[int]]]:
        n = len(_m(inputs, INPUT_SEQ_LENS, ()))
        rids, bkeys = rt_meta.explicit_row_request_ids(inputs), rt_meta.request_row_keys(inputs)
        lin_rows, keys, seen = [_cbt_linear_row(inputs, i, page_size=self._page_size) for i in range(n)], [], set()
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
        self._prefix_ckpts[bp], self._tail_ckpts[tk] = cloned, (bp, cloned, self._ckpt_write_epoch)
        self._tail_ckpts.move_to_end(tk)
        while len(self._prefix_ckpts) > self._max_prefix:
            ev, _ = self._prefix_ckpts.popitem(last=False)
            if (cur := _m(self._tail_ckpts, (len(ev), ev[-1]))) is not None and cur[0] == ev:
                self._tail_ckpts.pop((len(ev), ev[-1]), None)

    def lookup_prefix_checkpoint(self, block_prefix: Sequence[int]) -> Optional[GdnStackStates]:
        bp = tuple(int(x) for x in block_prefix)
        if not self._reuse_cache or not bp:
            return None
        if (hit := _m(self._prefix_ckpts, bp)) is not None:
            self._prefix_ckpts.move_to_end(bp)
            return clone_row_state(hit, self.num_layers)
        tk = (len(bp), bp[-1])
        if (te := _m(self._tail_ckpts, tk)) is not None and te[0] != bp and not any(_m(self._block_write_epoch, b, 0) > te[2] for b in bp):
            self._tail_ckpts.move_to_end(tk)
            return clone_row_state(te[1], self.num_layers)
        return None

    def save_linear_checkpoint(self, block_id: int, kv_len: int, state: Any) -> None:
        b = int(block_id)
        if not self._reuse_cache or b < 0 or int(kv_len) <= 0:
            return
        cloned = clone_row_state(state, self.num_layers)
        if b in self._linear_ckpts:
            self._linear_ckpts.move_to_end(b)
        self._linear_ckpts[b] = (int(kv_len), cloned)
        self._active_linear_blocks.add(b)
        while len(self._linear_ckpts) > self._max_linear_ckpts:
            self._linear_ckpts.popitem(last=False)

    def linear_checkpoint_layer(self, block_id: int, li: int) -> Optional[Tuple[Any, Any]]:
        if (entry := _m(self._linear_ckpts, int(block_id))) is None:
            return None
        _, st = entry
        return None if (st.recurrent[li] is None or st.conv[li] is None) else (st.recurrent[li][0], st.conv[li][0])

    def _clear_linear_block_cache(self, b: int) -> None:
        ib = int(b)
        self._linear_ckpts.pop(ib, None)
        self._active_linear_blocks.discard(ib)
        for l in self._gdn_layers:
            self._staged_linear.pop((ib, l), None)
        if (old_k := self._blk_to_key.pop(ib, None)) is not None and old_k in self._key_to_blks:
            self._key_to_blks[old_k].discard(ib)

    def copy_linear_blocks(self, srcs: Sequence[int], dsts: Sequence[int], gdn_layers: Sequence[int]) -> None:
        if not self._gdn_layers or not gdn_layers:
            return
        import numpy as np
        lay_set, snaps = {int(l) for l in gdn_layers}, []
        for s, d in zip(srcs, dsts):
            sb, db, per_l = int(s), int(d), {}
            for l in gdn_layers:
                li = self._gdn_layers.index(int(l))
                if (sp := _m(self._staged_linear, (sb, int(l)))) is not None:
                    per_l[int(l)] = (np.array(sp[0], copy=True), np.array(sp[1], copy=True))
                elif (lp := self.linear_checkpoint_layer(sb, li)) is not None:
                    per_l[int(l)] = (np.array(lp[0], copy=True), np.array(lp[1], copy=True))
                elif (st := _m(self._states, _m(self._blk_to_key, sb, sb))) is not None and st.recurrent[li] is not None and st.conv[li] is not None:
                    per_l[int(l)] = (_clone_arr(st.recurrent[li])[0], _clone_arr(st.conv[li])[0])
            kvl = self._linear_ckpts[sb][0] if sb in self._linear_ckpts else int(_m(self._state_kv_len, _m(self._blk_to_key, sb, sb), 0) or 0)
            snaps.append((db, per_l, kvl))
        full_layer_copy = lay_set == set(self._gdn_layers)
        for db, per_l, kvl in snaps:
            if full_layer_copy:
                self._clear_linear_block_cache(db)
            else:
                self._linear_ckpts.pop(db, None)
                for l in gdn_layers:
                    self._staged_linear.pop((db, int(l)), None)
                if (old_k := self._blk_to_key.pop(db, None)) is not None and old_k in self._key_to_blks:
                    self._key_to_blks[old_k].discard(db)
            if not per_l:
                continue
            if full_layer_copy and kvl > 0 and len(per_l) == len(self._gdn_layers):
                st_d = GdnStackStates.fresh(1, self.num_layers)
                for li, l in enumerate(self._gdn_layers):
                    st_d.recurrent[li], st_d.conv[li] = per_l[l][0][None], per_l[l][1][None]
                if db in self._linear_ckpts:
                    self._linear_ckpts.move_to_end(db)
                self._linear_ckpts[db] = (int(kvl), st_d)
                while len(self._linear_ckpts) > self._max_linear_ckpts:
                    self._linear_ckpts.popitem(last=False)
            else:
                for l, (rc, cc) in per_l.items():
                    self._staged_linear[(db, l)] = (rc, cc)

    def invalidate_blocks(self, blocks: Sequence[int] = (), *, linear_blocks: Sequence[int] = ()) -> int:
        drop = {int(b) for b in blocks if int(b) > 0} if (self._reuse_cache and blocks) else set()
        lin_drop = {int(b) for b in linear_blocks if int(b) >= 0} if (self._reuse_cache and linear_blocks) else set()
        for lb in lin_drop:
            self._clear_linear_block_cache(lb)
        if not drop:
            return len(lin_drop)
        self._ckpt_write_epoch += 1
        for b in drop:
            self._block_write_epoch[b] = self._ckpt_write_epoch
        for tk in [k for k in self._tail_ckpts if k[1] in drop]:
            self._tail_ckpts.pop(tk, None)
        vic = [bp for bp in self._prefix_ckpts if any(b in drop for b in bp)]
        for bp in vic:
            self._prefix_ckpts.pop(bp, None)
            if (cur := _m(self._tail_ckpts, (len(bp), bp[-1]))) is not None and cur[0] == bp:
                self._tail_ckpts.pop((len(bp), bp[-1]), None)
        return len(vic)

    def _consume_staged_linear(self, match_blk: int, raw_blks: Sequence[Optional[int]], seq_len: int) -> Optional[GdnStackStates]:
        if not any((match_blk, l) in self._staged_linear for l in self._gdn_layers):
            return None
        self._linear_ckpts.pop(int(match_blk), None)
        st = GdnStackStates.fresh(1, self.num_layers)
        for li, l in enumerate(self._gdn_layers):
            if (pair := self._staged_linear.pop((match_blk, l), None)) is not None:
                st.recurrent[li], st.conv[li] = pair[0][None], pair[1][None]
        if self._reuse_cache and seq_len > 0 and seq_len % self._page_size == 0:
            slot_idx = seq_len // self._page_size - 1
            if slot_idx < len(raw_blks) and raw_blks[slot_idx] is not None and int(raw_blks[slot_idx]) == int(match_blk):
                self.save_linear_checkpoint(int(match_blk), seq_len, st)
        for bi, ob in enumerate(raw_blks):
            if ob is None or int(ob) == int(match_blk) or not any(((ib := int(ob)), l) in self._staged_linear for l in self._gdn_layers):
                continue
            end_kv = (bi + 1) * self._page_size
            if self._reuse_cache and end_kv <= seq_len:
                st_o = GdnStackStates.fresh(1, self.num_layers)
                for li, l in enumerate(self._gdn_layers):
                    if (pair := self._staged_linear.pop((ib, l), None)) is not None:
                        st_o.recurrent[li], st_o.conv[li] = pair[0][None], pair[1][None]
                self.save_linear_checkpoint(ib, end_kv, st_o)
            else:
                for l in self._gdn_layers:
                    self._staged_linear.pop((ib, l), None)
        return st

    def pending_verify_rollbacks(self, inputs: Mapping[str, Any]) -> Dict[Any, int]:
        seq_lens = list(_m(inputs, INPUT_SEQ_LENS, ()))
        if not seq_lens or not self._verify_windows:
            return {}
        keys, _ = self._resolve_keys(inputs)
        fresh = set(rt_meta.fresh_request_rows(inputs))
        out: Dict[Any, int] = {}
        for i in range(len(seq_lens)):
            if i in fresh or (k := keys[i]) is None:
                continue
            if (vw := _m(self._verify_windows, k)) is not None and vw[0] <= int(seq_lens[i]) < vw[1]:
                out[k] = int(seq_lens[i]) - vw[0]
        return out

    def resolve_decode_pool_batch(self, keys: Sequence[Any], owners: Sequence[int], slots_per_dp: int, gdn_st: Any) -> Tuple[List[int], List[int], List[bool], List[Tuple[Any, List[int], List[int]]], List[int], List[Any]]:
        canon = lambda k: (k[1] if (type(k) is tuple and len(k) == 2 and k[0] == "blk" and type(k[1]) is int and k[1] > 0) else k)
        ckeys = [canon(k) for k in keys]
        meta_map = {k: (ir, rb, row) for k, ir, rb, row in self._last_decode_rows}
        rows_in = gdn_st.lazy_rows if (gdn_st is not None and "_is_lazy_gdn_incoming" in dir(gdn_st)) else None
        protected = {self._resident_slots[k] for k in ckeys if k in self._resident_slots}
        g_slots, rb_vals, has_vals, dev_groups, host_slots, host_rows = [], [], [], {}, [], []

        def _alloc_slot_on_rank(r: int) -> int:
            lo, hi = r * slots_per_dp, (r + 1) * slots_per_dp
            if (free := next((cand for cand in range(lo, hi) if cand not in self._slot_to_key), None)) is not None:
                return free
            vic_sl = next((sl for sl in range(lo, hi) if sl not in protected), lo)
            if (vk := self._slot_to_key.pop(vic_sl, None)) is not None:
                if vk in self._states and self._gdn_pool is not None:
                    self._states[vk] = self._materialize_slot_host(vic_sl)
                self._resident_slots.pop(vk, None)
                self._verify_windows.pop(vk, None)
                self._pool_kv_len.pop(vk, None)
            return vic_sl

        for i, k in enumerate(ckeys):
            r = int(owners[i])
            lo, hi = r * slots_per_dp, (r + 1) * slots_per_dp
            is_res, rb_i, row_obj = meta_map[k] if k in meta_map else (False, -1, (rows_in[i] if (rows_in is not None and i < len(rows_in)) else None))
            cur_sl = self._resident_slots[k] if k in self._resident_slots else None
            if cur_sl is not None and lo <= cur_sl < hi:
                sl = cur_sl
            else:
                if cur_sl is not None:
                    if is_res and self._gdn_pool is not None:
                        row_obj, is_res = self._materialize_slot_host(cur_sl), False
                    self._slot_to_key.pop(cur_sl, None)
                    self._resident_slots.pop(k, None)
                sl = _alloc_slot_on_rank(r)
                self._resident_slots[k], self._slot_to_key[sl] = sl, k
                protected.add(sl)
            g_slots.append(sl)
            if is_res:
                rb_vals.append(rb_i)
                has_vals.append(True)
            elif row_obj is not None:
                rb_vals.append(-1)
                has_vals.append(True)
                if type(row_obj) is LazyGdnRow and row_obj.parent is not None and row_obj.parent.conv_stack is not None:
                    pid = id(row_obj.parent)
                    if pid not in dev_groups:
                        dev_groups[pid] = (row_obj.parent, [], [])
                    dev_groups[pid][1].append(int(row_obj.parent.rows[row_obj.row_idx]))
                    dev_groups[pid][2].append(sl)
                else:
                    host_slots.append(sl)
                    host_rows.append(row_obj)
            else:
                rb_vals.append(-1)
                has_vals.append(False)
        return g_slots, rb_vals, has_vals, list(dev_groups.values()), host_slots, host_rows

    def incoming(self, inputs: Mapping[str, Any]) -> Optional[GdnStackStates]:
        seq_lens = list(_m(inputs, INPUT_SEQ_LENS, ()))
        if not seq_lens:
            return None
        keys, lin_rows = self._resolve_keys(inputs)
        raw_lin_rows = [_cbt_linear_raw_row(inputs, i, page_size=self._page_size) for i in range(len(seq_lens))]
        fresh = set(rt_meta.fresh_request_rows(inputs))
        self._pending_keys, released = list(keys), []
        self._last_decode_rows = []
        for idx in fresh:
            if (k := keys[idx]) is not None and self._pop_state(k, drop_active=True) and k not in released:
                released.append(k)
        rows, carry, bts = [None] * len(seq_lens), False, _m(inputs, INPUT_BLOCK_TABLES, ())
        for i in range(len(seq_lens)):
            if i in fresh:
                self._last_decode_rows.append((keys[i], False, -1, None))
                continue
            k, sl, lb, raw_lb = keys[i], int(seq_lens[i]), lin_rows[i], raw_lin_rows[i]
            tail = lb[-1] if lb else None
            slot_idx = (sl - 1) // self._page_size if sl > 0 else -1
            slot_blk = raw_lb[slot_idx] if (0 <= slot_idx < len(raw_lb)) else None
            if k is None:
                raise RuntimeError(f"row {i} 无请求身份，无法恢复 GDN 状态")
            if k in self._resident_slots and self._gdn_pool is not None:
                if (vw := _m(self._verify_windows, k)) is not None and vw[0] <= sl < vw[1]:
                    self._states.move_to_end(k)
                    rows[i], carry = _m(self._states, k), True
                    self._last_decode_rows.append((k, True, sl - vw[0], None))
                    continue
                if _m(self._pool_kv_len, k) == sl:
                    self._states.move_to_end(k)
                    rows[i], carry = _m(self._states, k), True
                    self._last_decode_rows.append((k, True, -1, None))
                    continue
                self._release_gdn_slot(k)
            matched_blk = next(
                (c for c in (slot_blk, tail) if c is not None and any((c, l) in self._staged_linear for l in self._gdn_layers)),
                None,
            )
            if matched_blk is not None and (st_s := self._consume_staged_linear(matched_blk, raw_lb, sl)) is not None:
                self._states[k] = st_s
                self._states.move_to_end(k)
                self._state_kv_len[k] = sl
                self._bind_linear_block(matched_blk, k)
                rows[i], carry = st_s, True
                self._last_decode_rows.append((k, False, -1, st_s))
                continue
            st, cl = _m(self._states, k), _m(self._state_kv_len, k)
            if st is not None and (cl is None or cl == sl):
                self._states.move_to_end(k)
                rows[i], carry = st, True
                self._last_decode_rows.append((k, False, -1, st))
                continue
            nf, bt = sl // self._page_size, (bts[i] if i < len(bts) else ())
            if self._reuse_cache and sl > 0:
                if sl % self._page_size == 0 and 0 < nf <= len(bt) and (hit := self.lookup_prefix_checkpoint(bt[:nf])) is not None:
                    rows[i], carry = hit, True
                    self._last_decode_rows.append((k, False, -1, hit))
                    continue
                if slot_blk is not None and (lhit := _m(self._linear_ckpts, slot_blk)) is not None and lhit[0] == sl:
                    self._linear_ckpts.move_to_end(slot_blk)
                    cloned_l = clone_row_state(lhit[1], self.num_layers)
                    rows[i], carry = cloned_l, True
                    self._last_decode_rows.append((k, False, -1, cloned_l))
                    continue
            if st is None and lb:
                recovered = None
                for cand in (*( (slot_blk,) if slot_blk is not None else () ), *reversed(lb)):
                    if (bk := _m(self._blk_to_key, cand)) is not None:
                        bst, bcl = _m(self._states, bk), _m(self._state_kv_len, bk)
                        if bst is not None and bcl == sl:
                            recovered = clone_row_state(bst, self.num_layers)
                            break
                if recovered is not None:
                    self._states[k] = recovered
                    self._states.move_to_end(k)
                    self._state_kv_len[k] = sl
                    rows[i], carry = recovered, True
                    self._last_decode_rows.append((k, False, -1, recovered))
                    continue
            if not self.allow_unseen_decode:
                raise RuntimeError(f"request key {k!r} 不在 store 中" if st is None else f"request key {k!r} kv_len {cl} != {sl} 不在 store")
            self._last_decode_rows.append((k, False, -1, None))
        self.last_plan = RequestStatePlan(
            keys=keys, fresh_rows=sorted(fresh),
            continuing_rows=[i for i in range(len(seq_lens)) if i not in fresh and keys[i] is not None],
            released_keys=released,
        )
        return None if not carry else LazyGdnIncoming(rows, self.num_layers, self._concat, self._zeros)

    def outgoing(self, inputs: Mapping[str, Any], gdn_states: Any, *, resolved_tok_dev: Any = None, canon_starts: Optional[Sequence[int]] = None, mrope_pos: Any = None) -> List[Any]:
        del resolved_tok_dev, canon_starts, mrope_pos
        seq_lens = list(_m(inputs, INPUT_SEQ_LENS, ()))
        if gdn_states is None or int(gdn_states.num_seqs) != len(seq_lens):
            raise ValueError(f"gdn_states.num_seqs != len(seq_lens)={len(seq_lens)}")
        keys = self._pending_keys if (self._pending_keys is not None and len(self._pending_keys) == len(seq_lens)) else self._resolve_keys(inputs)[0]
        self._pending_keys, cu_q, evicted = None, _m(inputs, INPUT_CU_SEQLENS), []
        is_tv = bool(_m(inputs, INPUT_IS_TARGET_VERIFY))
        is_pool = "_is_gdn_pool_resident" in dir(gdn_states) and bool(gdn_states._is_gdn_pool_resident)
        is_lp = bool(gdn_states._is_spmd_stacked)
        if is_pool:
            self._gdn_pool = gdn_states.pool
        host_c = host_r = None
        if is_lp and self._offload_to_host and any((k is not None or rt_meta.cache_block_tail(inputs, "linear", i, page_size=self._page_size) is not None) for i, k in enumerate(keys)):
            import jax
            cs_raw, rs_raw = gdn_states.conv_stack, gdn_states.rec_stack
            host_c, host_r = jax.device_get((cs_raw, rs_raw)) if (cs_raw is not None and rs_raw is not None) else (None if cs_raw is None else jax.device_get(cs_raw), None if rs_raw is None else jax.device_get(rs_raw))
        for i, k in enumerate(keys):
            tail = rt_meta.cache_block_tail(inputs, "linear", i, page_size=self._page_size)
            if k is None and tail is not None:
                k = ("lin", tail)
            if k is None:
                continue
            c0 = int(cu_q[i]) if (cu_q is not None and i < len(cu_q)) else i
            c1 = int(cu_q[i + 1]) if (cu_q is not None and i + 1 < len(cu_q)) else (c0 + 1)
            q_i = max(0, c1 - c0)
            new_kv_len = int(seq_lens[i]) + q_i
            if is_pool:
                sl_i = int(gdn_states.slots[i])
                self._resident_slots[k], self._slot_to_key[sl_i], self._pool_kv_len[k] = sl_i, k, new_kv_len
                if (is_tv or q_i > 1) and int(seq_lens[i]) >= 0:
                    self._verify_windows[k] = (int(seq_lens[i]), new_kv_len)
                else:
                    self._verify_windows.pop(k, None)
                stored_row: Any = GdnStackStates(1, self.num_layers, _PoolSlotView(self, k, "c", self.num_layers), _PoolSlotView(self, k, "r", self.num_layers))
            else:
                self._release_gdn_slot(k)
                if is_lp and self._offload_to_host:
                    import numpy as np
                    r_slot = int(gdn_states.rows[i])
                    st_host = GdnStackStates.fresh(1, self.num_layers)
                    if host_c is not None:
                        st_host.conv = [np.ascontiguousarray(host_c[li][r_slot : r_slot + 1]) for li in range(self.num_layers)]
                    if host_r is not None:
                        st_host.recurrent = [np.ascontiguousarray(host_r[li][r_slot : r_slot + 1]) for li in range(self.num_layers)]
                    stored_row = st_host
                elif is_lp:
                    cs_st, rs_st = gdn_states.conv_stack, gdn_states.rec_stack
                    ref_st = cs_st if cs_st is not None else rs_st
                    if ref_st is not None and int(ref_st[0].shape[0]) <= 1 and int(gdn_states.rows[i]) == 0:
                        stored_row = GdnStackStates(1, self.num_layers, list(cs_st) if cs_st is not None else [None] * self.num_layers, list(rs_st) if rs_st is not None else [None] * self.num_layers)
                    else:
                        stored_row = LazyGdnRow(gdn_states, i, self.num_layers)
                else:
                    stored_row = clone_row_state(_RowSlice(gdn_states, i, self.num_layers), self.num_layers)
            if k in self._states:
                self._states.move_to_end(k)
            self._states[k] = stored_row
            self._state_kv_len[k] = new_kv_len
            if tail is not None:
                self._active_linear_blocks.add(int(tail))
                self._bind_linear_block(tail, k)
            active_keys = {ak for ak in keys if ak is not None} | {k}
            while len(self._states) > self.capacity:
                ev_cand = next((ek for ek in self._states if ek not in active_keys), None)
                if ev_cand is None:
                    raise RuntimeError(f"GDN state store capacity={self.capacity} exceeded by {len(self._states)} active batch requests")
                self._states.pop(ev_cand, None)
                self._state_kv_len.pop(ev_cand, None)
                self._release_gdn_slot(ev_cand)
                self._unbind_key_blocks(ev_cand)
                evicted.append(ev_cand)
        return evicted

    def release_request(self, request_id: int) -> bool:
        rid = int(request_id)
        ok = self._pop_state(rid, drop_active=True)
        return bool((self._pop_state(rt_meta.rid_key(rid), drop_active=True) | ok) if 0 <= rid < (1 << 62) else ok)

    def state_summary(self) -> Dict[str, Any]:
        return {"capacity": self.capacity, "live_requests": len(self._states), "keys": list(self._states.keys()), "reuse_cache": self._reuse_cache, **({"prefix_checkpoints": len(self._prefix_ckpts)} if self._reuse_cache else {})}
