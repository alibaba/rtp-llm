# -*- coding: utf-8 -*-
"""Fused H2D-minimized commit->propose bridge JITs for Qwen3.8 MTP."""
from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_CACHE_DEVICE_HIDDEN, INPUT_CAPTURE_AUX_HIDDEN, INPUT_COMPUTE_LM_HEAD, INPUT_IS_TARGET_VERIFY,
    INPUT_LAST_TOKEN_ONLY, INPUT_NEED_ALL_LOGITS, INPUT_RETURN_SAMPLED_TOKENS, MODE_DECODE, MODE_PREFILL,
    MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_PAIRED_HIDDENS,
    TensorPayload,
)
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms, rope as rope_mod, sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, bf16_wire, pd_wire, runner_base, spmd_mesh

from . import batch_types as qbt

_DP_AXIS = "b"
_PREFILL_Q_BUCKETS = (128, 512, 1024)

__all__ = [
    "DeviceOnlyAuxFuture",
    "build_qwen38_step_output",
    "commit_and_propose_device",
    "commit_fast",
    "copy_draft_pool_pages",
    "cow_resolve_table",
    "enter_draft_seqs",
    "evacuate_cow_pages",
    "extract_mtp_request_ids",
    "get_pack_fn",
    "get_single_bridge_fn",
    "kv_write_draft_cleanup",
    "merge_pools_slices",
    "mtp_seq_attn_chunked",
    "record_idx_state_blocks_on_face",
    "release_draft_request",
    "resolve_qwen38_lm_head",
    "runner_mtp_commit",
]


def extract_mtp_request_ids(inputs: Mapping[str, Any], n: int) -> Optional[List[Optional[str]]]:
    if batch_meta.INPUT_REQUEST_IDS not in inputs or inputs[batch_meta.INPUT_REQUEST_IDS] is None:
        return None
    raw = inputs[batch_meta.INPUT_REQUEST_IDS]
    if type(raw) not in (list, tuple) or len(raw) != int(n):
        raise ValueError(f"{batch_meta.INPUT_REQUEST_IDS} must be list of length {n}, got {raw!r}")
    return [None if v is None else str(v) for v in raw]


def _alloc_free_draft_page(face: Any, exclude: set) -> Optional[int]:
    active = {int(p) for tbl in face._tables.values() for p in tbl}
    hard_used = exclude | active | face._imported_pages | face._cow_targets
    soft_used = hard_used | set(face._page_cov)
    for used in (soft_used, hard_used):
        for cand in range(int(face.num_pages) - 1, -1, -1):
            if cand not in used:
                return cand
    return None


def copy_draft_pool_pages(face: Any, pairs: Sequence[Tuple[int, int]]) -> None:
    if not pairs:
        return
    np, jax = qbt._np(), face._jax
    src_np = np.asarray([int(s) for s, _ in pairs], dtype=np.int32)
    dst_np = np.asarray([int(d) for _, d in pairs], dtype=np.int32)
    fn = face._copy_page_fn
    if fn is None:
        fn = face._copy_page_fn = jax.jit(
            lambda *ps_ix: tuple(p.at[ps_ix[-1]].set(p[ps_ix[-2]]) for p in ps_ix[:-2]),
            donate_argnums=(0, 1, 2, 3),
            out_shardings=(face._repl,) * 4,
        )
    face._pools[:] = list(fn(*face._pools, face._place_repl(src_np), face._place_repl(dst_np)))
    for s_p, d_p in pairs:
        si, di = int(s_p), int(d_p)
        if si in face._page_cov:
            face._page_cov[di] = face._page_cov[si]
        if si in face._idx_state_meta:
            face._idx_state_meta[di] = face._idx_state_meta[si]
        if si in face._staged_idx_state:
            face._staged_idx_state[di] = face._staged_idx_state[si].copy()


def evacuate_cow_pages(face: Any, incoming_pages: Sequence[int]) -> None:
    inc_set = {int(b) for b in incoming_pages}
    hits = inc_set & face._cow_targets
    if not hits:
        return
    mv: List[Tuple[int, int]] = []
    repl: List[Tuple[Any, int, int, int]] = []
    excl = set(inc_set)
    for (k, ext_p), cow_p in list(face._cow_pages.items()):
        if cow_p not in hits:
            continue
        new_p = _alloc_free_draft_page(face, excl)
        if new_p is None:
            raise face._err_cls(f"draft COW pool exhausted evacuating page {cow_p}")
        excl.add(new_p)
        mv.append((cow_p, new_p))
        repl.append((k, ext_p, cow_p, new_p))
    copy_draft_pool_pages(face, mv)
    for k, ext_p, old_p, new_p in repl:
        face._cow_pages[(k, ext_p)] = new_p
        face._cow_targets.add(new_p)
        if k in face._tables:
            face._tables[k] = [new_p if int(x) == old_p else int(x) for x in face._tables[k]]
    still = set(face._cow_pages.values())
    for _, _, old_p, _ in repl:
        if old_p not in still:
            face._cow_targets.discard(old_p)
            face._page_cov.pop(old_p, None)
            face._idx_state_meta.pop(old_p, None)
            face._staged_idx_state.pop(old_p, None)


def cow_resolve_table(face: Any, seq_key: Any, tbl: Sequence[int], dkl_i: int) -> List[int]:
    eff = [face._cow_pages[(seq_key, int(b))] if (seq_key, int(b)) in face._cow_pages else int(b) for b in tbl]
    if dkl_i <= 0 or type(seq_key) is not tuple:
        return eff
    ppt = max(1, int(face.page_tokens))
    need_pages = min(len(eff), (dkl_i + ppt - 1) // ppt)
    pairs: List[Tuple[int, int]] = []
    excl = set(eff) | {int(b) for b in tbl}
    for idx in range(need_pages):
        ext_p, cur_p = int(tbl[idx]), eff[idx]
        if (seq_key, ext_p) in face._cow_pages:
            continue
        if not any(k != seq_key and cur_p in otbl for k, otbl in face._tables.items()):
            continue
        cow_p = _alloc_free_draft_page(face, excl)
        if cow_p is not None:
            excl.add(cow_p)
            pairs.append((cur_p, cow_p))
            face._cow_pages[(seq_key, ext_p)] = cow_p
            face._cow_targets.add(cow_p)
            eff[idx] = cow_p
        elif idx == need_pages - 1 and (dkl_i % ppt) != 0:
            raise face._err_cls(f"draft COW pool exhausted for shared page {cur_p}")
    if pairs:
        copy_draft_pool_pages(face, pairs)
    return eff


def release_draft_request(face: Any, request_id: Any) -> bool:
    seq_key = ("rid", str(request_id))
    with face._pool_lock:
        had = (seq_key in face._seqs) or (seq_key in face._tables)
        face._seqs.pop(seq_key, None)
        face._tables.pop(seq_key, None)
        face._jit_owned.discard(seq_key)
        drop_keys = [ck for ck in face._cow_pages if ck[0] == seq_key]
        freed = [face._cow_pages.pop(ck) for ck in drop_keys]
        if freed:
            still = set(face._cow_pages.values())
            for cp in freed:
                if cp not in still:
                    face._cow_targets.discard(cp)
                    face._page_cov.pop(cp, None)
                    face._idx_state_meta.pop(cp, None)
                    face._staged_idx_state.pop(cp, None)
        return had or bool(freed)


def kv_write_draft_cleanup(face: Any, blocks: Sequence[int]) -> None:
    b_ints = [int(b) for b in blocks]
    evacuate_cow_pages(face, b_ints)
    b_set = set(b_ints)
    for k in [rk for rk, rtbl in face._tables.items() if type(rk) is tuple and rtbl and int(rtbl[0]) in b_set]:
        release_draft_request(face, k[1])


def enter_draft_seqs(
    face: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int],
    request_ids: Optional[Sequence[Any]] = None,
) -> Tuple[List[Any], List[List[int]]]:
    with face._pool_lock:
        np = qbt._np()
        if len(block_tables) != len(draft_kv_lens) or not block_tables:
            raise face._err_cls("block_tables/draft_kv_lens empty or length mismatch")
        rids = request_ids if request_ids is not None else face._current_request_ids()
        d_idx, tails, face._pending_idx_state_tails, seqs, eff_tables = int(face._pools[3].shape[-1]), face._pending_idx_state_tails, None, [], []
        for row_i, (tbl, dkl) in enumerate(zip(block_tables, draft_kv_lens)):
            if not tbl or any(not 0 <= int(b) < face.num_pages for b in tbl):
                raise face._err_cls("draft block_table invalid")
            evacuate_cow_pages(face, tbl)
            root, dkl_i = int(tbl[0]), int(dkl)
            rid_i = rids[row_i] if (rids is not None and row_i < len(rids)) else None
            seq_key: Any = ("rid", str(rid_i)) if rid_i is not None else root
            st = face._seqs[seq_key] if seq_key in face._seqs else None
            probe_tbl = [face._cow_pages[(seq_key, int(b))] if (seq_key, int(b)) in face._cow_pages else int(b) for b in tbl]
            all_cov, imported = face._is_prefix_covered(probe_tbl, dkl_i), (root in face._imported_pages)
            tail_i = tails[row_i] if (tails is not None and row_i < len(tails)) else None
            need_mat = dkl_i > (0 if st is None else st.kv_len)
            if st is None:
                if dkl_i != 0 and not imported and not all_cov:
                    raise face._err_cls(f"new draft seq (root {root}) kv_len={dkl} != 0")
                st = face._seqs[seq_key] = face._seq_cls(dkl_i, np.zeros((0, d_idx), np.float32))
            else:
                if dkl_i > st.kv_len and not imported and not all_cov:
                    raise face._err_cls(f"draft seq (root {root}) kv_len {dkl} > pool {st.kv_len}")
                if 0 < dkl_i <= st.kv_len and not imported and not all_cov:
                    raise face._err_cls(f"draft seq (root {root}) kv_len={dkl} prefix uncovered")
                st.kv_len = dkl_i
                if dkl_i == 0:
                    prev_tbl = face._tables[seq_key] if seq_key in face._tables else ()
                    for b in {int(x) for x in tbl} | {int(x) for x in prev_tbl}:
                        face._page_cov.pop(int(b), None)
                    st.idx_state = np.zeros((0, d_idx), np.float32)
            eff_tbl = cow_resolve_table(face, seq_key, tbl, dkl_i)
            for b in tbl:
                face._imported_pages.discard(int(b))
            if need_mat:
                face._materialize_staged_idx_state(eff_tbl, dkl_i, tail_i)
            face._tables[seq_key] = eff_tbl
            face._jit_owned.add(seq_key)
            seqs.append(st)
            eff_tables.append(eff_tbl)
        return seqs, eff_tables


def record_idx_state_blocks_on_face(
    face: Any, block_tables: Sequence[Sequence[int]], state_tails: Optional[Sequence[Optional[int]]],
    request_ids: Optional[Sequence[Any]] = None,
) -> None:
    with face._pool_lock:
        rids = request_ids if request_ids is not None else face._current_request_ids()
        for i, tbl in enumerate(block_tables):
            if not tbl:
                continue
            rid_i = rids[i] if (rids is not None and i < len(rids)) else None
            seq_key: Any = ("rid", str(rid_i)) if rid_i is not None else int(tbl[0])
            st = face._seqs[seq_key] if seq_key in face._seqs else None
            if st is None:
                continue
            etbl = face._tables[seq_key] if seq_key in face._tables else tbl
            tpg = int(etbl[min(len(etbl) - 1, max(0, st.kv_len - 1) // face.page_tokens)])
            info = (seq_key, tpg, int(st.kv_len))
            face._idx_state_meta[tpg] = info
            if state_tails is not None and i < len(state_tails) and state_tails[i] is not None:
                face._idx_state_meta[int(state_tails[i])] = info


class DeviceOnlyAuxFuture(async_chain.MultiTensorFuture):
    """MultiTensorFuture keeping aux on device (zero D2H/wire) while expanding last-only sample."""

    def __init__(self, hidden: Any, aux: Any, *, lt_idx: Optional[Sequence[int]] = None, total_tokens: int = 0) -> None:
        super().__init__(hidden, aux)
        self._lt_idx = list(lt_idx) if lt_idx else None
        self._total_tokens = int(total_tokens)

    def device_get(self) -> Any:
        np = qbt._np()
        with self._lock:
            if self._cached_hidden is not None:
                return self._cached_hidden
        host_h = bf16_wire.as_bf16_u16(self._hidden_fut.device_get())
        if self._lt_idx and self._total_tokens > len(self._lt_idx) and int(host_h.shape[0]) == len(self._lt_idx):
            exp = np.zeros((self._total_tokens, int(host_h.shape[1])), np.uint16)
            exp[np.asarray(self._lt_idx, np.int64)] = host_h
            host_h = exp
        elif self._total_tokens > int(host_h.shape[0]):
            raise ValueError(
                f"DeviceOnlyAuxFuture missing matching lt_idx={self._lt_idx!r} to expand {int(host_h.shape[0])} rows to {self._total_tokens}"
            )
        with self._lock:
            self._cached_hidden = host_h
            return host_h

    def aux_wire(self, total_tokens: int) -> None:
        del total_tokens
        return None


def merge_pools_slices(
    lax: Any, jnp: Any, n: int, old_ps: Sequence[Any], new_ps: Sequence[Any],
    w_tok: Any, w_k: Any, w_v: Any, w_r: Any, w_brows: Any, w_bvals: Any,
) -> List[Any]:
    if n <= 1:
        return list(new_ps)
    ag = lambda a: lax.all_gather(a, _DP_AXIS, axis=0, tiled=True)
    all_tok, all_k, all_v, all_r = ag(w_tok), ag(w_k), ag(w_v), ag(w_r)
    all_br, all_bv = ag(w_brows), ag(w_bvals)
    p0, p1, p2, p3 = old_ps
    return [
        p0.reshape(-1, *p0.shape[2:]).at[all_tok].set(all_k).reshape(p0.shape),
        p1.reshape(-1, *p1.shape[2:]).at[all_tok].set(all_v).reshape(p1.shape),
        p2.reshape(-1, *p2.shape[2:]).at[all_br].set(all_bv).reshape(p2.shape),
        p3.reshape(-1, *p3.shape[2:]).at[all_tok].set(all_r).reshape(p3.shape),
    ]


def mtp_seq_attn_chunked(
    lax: Any, jnp: Any, cfg: Any, qw: Any,
    q_idx_s: Any, q_attn_s: Any, gate_s: Any, pos_s: Any, prev: Any, qn: Any, pgs: Any,
    p_k: Any, p_v: Any, p_b: Any, p_r: Any, topk_s: Any, freeze: Any, pad_page: Any,
    *, qq: int, pp: int, pt: int, pb: int, c: int, k_top: int, h_n: int, kvh: int, d: int, di: int,
    neg_val: float, atol_val: float,
) -> Tuple[Any, Any, Any, Any, Any]:
    span, nb_max, cap, rep = pp * pt, pp * pb, (qq + c - 1) // c, h_n // kvh
    now = prev + qn
    b0, j_v = prev // c, jnp.arange(cap, dtype=jnp.int32)
    tj = (b0 + j_v)[:, None] * c + jnp.arange(c, dtype=jnp.int32)[None, :]
    tcl = jnp.clip(tj, 0, span - 1)
    pooled = norms.zero_centered_rms_norm(
        jnp.mean(p_r[pgs[tcl // pt] * pt + tcl % pt].astype(jnp.float32), axis=1),
        qw.indexer.k_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax,
    )
    cb, sb = qbt._cos_sin(jnp, tj[:, 0], cfg)
    bcl = jnp.clip(b0 + j_v, 0, nb_max - 1)
    brows = pgs[bcl // pb] * pb + bcl % pb
    bw_mask = ((tj[:, 0] + c) <= now) & (qn > 0)
    brows_safe = jnp.where(bw_mask, brows, jnp.int32(pad_page * pb))
    b_new = rope_mod.apply_partial_rope(pooled[:, None, :], cb, sb, jnp=jnp)[:, 0, :].astype(p_b.dtype)
    b_val = jnp.where(bw_mask[:, None], b_new, p_b[brows_safe])
    p_b = p_b.at[brows_safe].set(b_val)

    cos_sp, sin_sp = qbt._cos_sin(jnp, jnp.arange(span, dtype=jnp.int32), cfg)
    ar_k, blks_all = jnp.arange(span, dtype=jnp.int32), jnp.arange(nb_max, dtype=jnp.int32)
    att_dt = jnp.bfloat16 if (p_k.dtype == jnp.bfloat16 or qq > 64) else jnp.float32
    idx_k_bf = p_b[pgs[blks_all // pb] * pb + blks_all % pb].astype(att_dt)
    k_r_bf = rope_mod.apply_partial_rope(p_k[pgs[ar_k // pt] * pt + ar_k % pt].astype(jnp.float32), cos_sp, sin_sp, jnp=jnp).astype(att_dt)
    v_r_bf = p_v[pgs[ar_k // pt] * pt + ar_k % pt].astype(att_dt)
    k_sel, now_min1 = min(k_top, nb_max), jnp.maximum(now, jnp.int32(1))

    def _run_blk(qi_b: Any, qa_b: Any, g_b: Any, p_b_pos: Any, tk_b: Any, qb: int) -> Tuple[Any, Any]:
        cq, sq = qbt._cos_sin(jnp, p_b_pos, cfg)
        qi_r = rope_mod.apply_partial_rope(qi_b, cq, sq, jnp=jnp).astype(att_dt)
        q_r = rope_mod.apply_partial_rope(qa_b, cq, sq, jnp=jnp).astype(att_dt)
        sc = jnp.sum(jnp.maximum(lax.dot_general(qi_r, idx_k_bf, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32), jnp.float32(0.0)), axis=1) * jnp.float32(di ** -0.5)
        tv, order = lax.top_k(jnp.where((blks_all * c + c - 1)[None, :] <= p_b_pos[:, None], sc, jnp.float32(neg_val)), k_sel)
        sel_n = jnp.where(tv > jnp.float32(atol_val), order, jnp.int32(-1)).astype(jnp.int32)
        if k_top > k_sel:
            sel_n = jnp.pad(sel_n, ((0, 0), (0, k_top - k_sel)), constant_values=-1)
        sel = jnp.where(freeze != 0, tk_b, sel_n)
        mask = (ar_k[None, :] <= p_b_pos[:, None]) & (jnp.any(sel[:, None, :] == blks_all[None, :, None], axis=-1)[:, ar_k // c] | (ar_k[None, :] >= ((p_b_pos + 1) // c * c)[:, None]))
        q_5d = q_r.reshape(qb, kvh, rep, d)
        scores = lax.dot_general(q_5d, k_r_bf, (((3,), (2,)), ((1,), (1,))), preferred_element_type=jnp.float32) * jnp.float32(d ** -0.5)
        attn = jnp.where(mask[None, :, None, :], scores, jnp.finfo(jnp.float32).min)
        ea = jnp.exp(attn - jnp.max(attn, axis=-1, keepdims=True)) * (ar_k[None, None, None, :] < now_min1)
        probs = (ea / jnp.maximum(jnp.sum(ea, axis=-1, keepdims=True), jnp.float32(1e-30))).astype(att_dt)
        ctx = lax.dot_general(probs, v_r_bf, (((3,), (0,)), ((0,), (1,))), preferred_element_type=jnp.float32).transpose(1, 0, 2, 3).reshape(qb, h_n * d)
        return lin_mod.bf16_dot(ctx * norms.sigmoid(g_b, jnp=jnp), qw.o_proj, lax=lax, jnp=jnp), sel

    q_blk = 64
    if qq > q_blk and (qq % q_blk) == 0:
        n_chunks = qq // q_blk
        o_dim = int(qw.o_proj.shape[0]) if hasattr_or_shape_zero(qw.o_proj) else h_n * d
        init_o = jnp.zeros((qq, o_dim), jnp.float32)
        init_tk = jnp.zeros((qq, k_top), jnp.int32)

        def _body(ci: Any, carry: Tuple[Any, Any]) -> Tuple[Any, Any]:
            acc_o, acc_tk = carry
            r0 = ci * jnp.int32(q_blk)
            qi_c = lax.dynamic_slice_in_dim(q_idx_s, r0, q_blk, axis=0)
            qa_c = lax.dynamic_slice_in_dim(q_attn_s, r0, q_blk, axis=0)
            g_c = lax.dynamic_slice_in_dim(gate_s, r0, q_blk, axis=0)
            p_c = lax.dynamic_slice_in_dim(pos_s, r0, q_blk, axis=0)
            tk_c = lax.dynamic_slice_in_dim(topk_s, r0, q_blk, axis=0)
            o_c, sel_c = _run_blk(qi_c, qa_c, g_c, p_c, tk_c, q_blk)
            return lax.dynamic_update_slice(acc_o, o_c.astype(jnp.float32), (r0, 0)), lax.dynamic_update_slice(acc_tk, sel_c, (r0, 0))

        out_s, sel_s = lax.fori_loop(0, n_chunks, _body, (init_o, init_tk))
    else:
        out_s, sel_s = _run_blk(q_idx_s, q_attn_s, gate_s, pos_s, topk_s, qq)
    return out_s, sel_s, brows_safe, b_val, p_b


def hasattr_or_shape_zero(w: Any) -> bool:
    shp = w.shape if "shape" in dir(w) else ()
    return len(shp) >= 1


def _is_wire_tuple(val: Any) -> bool:
    return type(val) in (tuple, list) and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview)


def _decode_tensor_payload(payload: TensorPayload) -> Any:
    payload.validate()
    dt = str(payload.dtype).lower()
    if dt == "bfloat16":
        return mtp_mod.mtp_hidden_from_wire(payload.data, list(payload.shape))
    np = qbt._np()
    if dt == "float32":
        return np.frombuffer(payload.data, dtype=np.float32).reshape(tuple(payload.shape)).copy()
    if dt == "float16":
        return np.frombuffer(payload.data, dtype=np.float16).reshape(tuple(payload.shape)).astype(np.float32)
    raise ValueError(f"unsupported paired_hiddens wire dtype: {payload.dtype!r}")


def _unwrap_device_future(val: Any) -> Any:
    if async_chain.DeviceFuture not in type(val).__mro__:
        return val
    kind = val._future_kind
    if kind == "multi":
        raw = val.aux_device if val.aux_device is not None else val.hidden_device
        if type(raw) in (tuple, list):
            items = [_unwrap_device_future(it) for it in raw]
            if len(items) == 1:
                return items[0]
            if any(mtp_mod._is_jax_array(it) for it in items):
                import jax.numpy as jnp
                return jnp.concatenate(items, axis=-1)
            np = qbt._np()
            return np.concatenate([np.asarray(it) for it in items], axis=-1)
        return _unwrap_device_future(raw)
    if kind == "jax":
        return val.array
    return val.device_get()


def _decode_paired_item(item: Any) -> Any:
    if type(item) is TensorPayload:
        return _decode_tensor_payload(item)
    if _is_wire_tuple(item):
        return _decode_tensor_payload(TensorPayload.from_wire(item))
    if async_chain.DeviceFuture in type(item).__mro__:
        return _unwrap_device_future(item)
    return item


def _decode_paired_hiddens(paired_hiddens: Any) -> Any:
    if type(paired_hiddens) is mtp_mod.DevicePairedHiddens:
        t = _unwrap_device_future(paired_hiddens.tensor)
        return paired_hiddens if t is paired_hiddens.tensor else mtp_mod.DevicePairedHiddens(t, rows=paired_hiddens.rows)
    if type(paired_hiddens) is TensorPayload:
        return _decode_tensor_payload(paired_hiddens)
    if _is_wire_tuple(paired_hiddens):
        return _decode_tensor_payload(TensorPayload.from_wire(paired_hiddens))
    if async_chain.DeviceFuture in type(paired_hiddens).__mro__:
        return _unwrap_device_future(paired_hiddens)
    if type(paired_hiddens) in (tuple, list):
        return [_decode_paired_item(item) for item in paired_hiddens]
    return paired_hiddens


def _prepare_paired_arrays(
    face: Any, paired_hiddens: Any, total_tokens: int, expect: int, err_cls: Any,
    *, require_device: bool = False, pad_cap: int = 0,
) -> Tuple[Optional[Any], Optional[Any], Optional[Sequence[int]]]:
    if paired_hiddens is None:
        raise err_cls("paired_hiddens must not be None")
    np, jax = qbt._np(), face._jax
    decoded = _decode_paired_hiddens(paired_hiddens)
    msg = "invalid commit_and_propose paired_hiddens shape" if require_device else "invalid commit paired_hiddens shape"
    if type(decoded) is mtp_mod.DevicePairedHiddens and mtp_mod._is_jax_array(decoded.tensor):
        p_t = decoded.tensor
        p_2d = p_t if p_t.ndim == 2 else p_t.reshape(-1, int(p_t.shape[-1]))
        src_rows = decoded.rows
        if int(p_2d.shape[1]) != expect or (len(src_rows) != total_tokens if src_rows is not None else int(p_2d.shape[0]) != total_tokens):
            raise err_cls(msg)
        p_dev = p_2d if (pd_wire.arr_sharding(p_2d) == face._repl) else jax.device_put(p_2d, face._repl)
        return p_dev, None, src_rows
    raw_p = mtp_mod.flatten_paired_hiddens(decoded)
    if mtp_mod._is_jax_array(raw_p):
        if tuple(int(d) for d in raw_p.shape) != (total_tokens, expect):
            raise err_cls(msg)
        p_dev = raw_p if (pd_wire.arr_sharding(raw_p) == face._repl) else jax.device_put(raw_p, face._repl)
        return p_dev, None, None
    p_host = np.asarray(raw_p, np.float32)
    if p_host.shape != (total_tokens, expect):
        raise err_cls(msg)
    if not require_device:
        return None, p_host, None
    if p_host.shape[0] < pad_cap:
        p_pad = np.zeros((pad_cap, expect), np.float32)
        p_pad[: p_host.shape[0]] = p_host
        p_host = p_pad
    return face._place_repl(p_host), None, None


def commit_fast(
    face: Any,
    accepted_tokens: Sequence[Sequence[int]],
    paired_hiddens: Any,
    block_tables: Sequence[Sequence[int]],
    draft_kv_lens: Sequence[int],
    *,
    mm_features: Optional[Sequence[Any]] = None,
    mm_feature_locs: Optional[Sequence[int]] = None,
    skip_greedy: bool = False,
    last_only_rows: bool = False,
) -> Tuple[Any, Optional[Any]]:
    with face._pool_lock:
        np, jax, xp = qbt._np(), face._jax, face._xp
        acc, batch, expect, ql, tables, dkl, seqs, seq_base = face._prep_commit(accepted_tokens, block_tables, draft_kv_lens)
        err_cls = face._err_cls if "_err_cls" in dir(face) else ValueError
        p_dev, p_host, src_rows = _prepare_paired_arrays(face, paired_hiddens, sum(ql), expect, err_cls)
        use_pre_qb = max(ql) > max(face.q_buckets)
        eff_q = tuple(sorted(set(face.q_buckets) | set(_PREFILL_Q_BUCKETS))) if use_pre_qb else tuple(face.q_buckets)
        chunk_q = max(eff_q)
        offs = [0] * batch
        h_ch, m_ch = ([[] for _ in range(batch)] if not last_only_rows else []), ([[] for _ in range(batch)] if not last_only_rows else [])
        last_s_pad = jax.jit(lambda _b=batch, _h=int(face.cfg.hidden_size): xp.zeros((_b, _h), xp.float32), out_shardings=face._repl)() if last_only_rows else None
        last_m_pad = jax.jit(lambda _b=batch, _e=expect: xp.zeros((_b, _e), xp.float32), out_shardings=face._repl)() if last_only_rows else None
        while any(offs[s] < ql[s] for s in range(batch)):
            act, cql, cqb, cb, cdkl, ctbl, cpps, id_p, po_p = face._next_commit_chunk(offs, ql, dkl, tables, acc, chunk_q, q_buckets=eff_q)
            if p_dev is not None:
                mi_in = _pack_chunk_padded(face, p_dev, act, cql, cqb, cb, offs, seq_base, expect, src_rows=src_rows)
            else:
                assert p_host is not None
                mi_in = np.zeros((cb * cqb, expect), np.float32)
                for j, s in enumerate(act):
                    mi_in[j * cqb : j * cqb + cql[j]] = p_host[seq_base[s] + offs[s] : seq_base[s] + offs[s] + cql[j]]
            mm_emb, mm_msk = face._build_chunk_mm(act, offs, cql, cqb, cb, seq_base, mm_features, mm_feature_locs)
            samp, mout, _, _ = face._run(cb, cqb, cpps, face._pack_ranks(cb, cqb, cpps, id_p, po_p, cdkl, cql, ctbl, 0), mi_in, mm_embeds=mm_emb, mm_mask=mm_msk)
            if last_only_rows:
                fin_ix = np.full((2, cb), -1, np.int32)
                cnt = 0
                for j, s in enumerate(act):
                    offs[s] += cql[j]
                    if offs[s] >= ql[s]:
                        fin_ix[0, cnt], fin_ix[1, cnt] = s, j * cqb + cql[j] - 1
                        cnt += 1
                if cnt > 0:
                    upd_fn = _get_upd_last_pad_fn(face, batch, cqb, int(face.cfg.hidden_size), expect)
                    last_s_pad, last_m_pad = upd_fn(last_s_pad, last_m_pad, samp, mout, face._place_repl(fin_ix))
            else:
                snp, mnp = spmd_mesh.to_host_np(jax, samp), spmd_mesh.to_host_np(jax, mout)
                for j, s in enumerate(act):
                    h_ch[s].append(snp[j * cqb : j * cqb + cql[j]])
                    m_ch[s].append(mnp[j * cqb : j * cqb + cql[j]])
                    offs[s] += cql[j]
        for s in range(batch):
            seqs[s].kv_len = dkl[s] + ql[s]
            face._record_page_cov(tables[s], dkl[s], ql[s])
        if last_only_rows:
            last_s_np = spmd_mesh.to_host_np(jax, last_s_pad, dtype=np.float32)[:batch]
            last_m_np = spmd_mesh.to_host_np(jax, last_m_pad, dtype=np.float32)[:batch]
            first_prop = [0] * batch if skip_greedy else [int(x) for x in face._greedy(last_s_np)[0]]
            return mtp_mod.MtpCommitResult([last_s_np[s : s + 1] for s in range(batch)], first_prop, last_m_np, [last_m_np[s : s + 1] for s in range(batch)], ql), (last_s_np, last_m_np)
        h_rows = [c[0] if len(c) == 1 else np.concatenate(c, 0) for c in h_ch]
        m_rows = [c[0] if len(c) == 1 else np.concatenate(c, 0) for c in m_ch]
        first_prop = [0] * batch if skip_greedy else [int(x) for x in face._greedy(np.stack([h_rows[s][-1] for s in range(batch)], 0))[0]]
        return mtp_mod.MtpCommitResult(h_rows, first_prop, np.stack([m_rows[s][-1] for s in range(batch)], 0), m_rows, ql), None


def runner_mtp_commit(runner: Any, face: Any, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    wrapped = runner._wrap_mtp_inputs(inputs) if "_wrap_mtp_inputs" in dir(runner) else dict(inputs)
    acc = [[int(t) for t in r] for r in wrapped[MTP_INPUT_ACCEPTED_TOKENS]]
    bts, dkl = wrapped[MTP_INPUT_DRAFT_BLOCK_TABLES], [int(x) for x in wrapped[MTP_INPUT_DRAFT_KV_LENS]]
    raw_p = wrapped[MTP_INPUT_PAIRED_HIDDENS]
    mm_kw = mtp_mod._extract_commit_mm_kwargs(wrapped)
    skip_greedy = bool(wrapped["skip_greedy"]) if "skip_greedy" in wrapped else False
    last_only_rows = bool(wrapped["last_only_rows"]) if "last_only_rows" in wrapped else False
    res, pair_np = commit_fast(face, acc, raw_p, bts, dkl, **mm_kw, skip_greedy=skip_greedy, last_only_rows=last_only_rows)
    if last_only_rows and pair_np is not None:
        last_s_np, last_m_np = pair_np
        return {
            "hidden_lens": [len(r) for r in acc],
            "first_proposal": [int(v) for v in res.first_proposal],
            "wire_hiddens_skipped": True,
            "last_only_rows_used": True,
            "last_hidden": mtp_mod.mtp_hidden_to_wire(last_s_np),
            "last_multi_hidden": mtp_mod.mtp_hidden_to_wire(last_m_np),
        }
    skip_w = bool(face.skip_wire_hiddens) if "skip_wire_hiddens" in dir(face) else False
    hw = mtp_mod._zero_wire([sum(len(r) for r in acc), mtp_mod._tensor_shape(res.last_hidden)[-1]]) if skip_w else mtp_mod._encode_rows(res.hiddens, mtp_mod.mtp_concat_rows, mtp_mod.mtp_hidden_to_wire)
    out: Dict[str, Any] = {
        "hiddens": hw, "hidden_lens": [len(r) for r in acc],
        "first_proposal": [int(v) for v in res.first_proposal], "last_hidden": mtp_mod.mtp_hidden_to_wire(res.last_hidden),
    }
    if res.multi_hiddens is not None and not skip_w:
        out["multi_hiddens"] = mtp_mod._encode_rows(res.multi_hiddens, mtp_mod.mtp_concat_rows, mtp_mod.mtp_hidden_to_wire)
    return out


def _slice_batch(arr: Any, batch: int) -> Any:
    return arr if int(arr.shape[0]) == batch else arr[:batch]


def get_pack_fn(face: Any, cb: int, cqb: int, expect: int) -> Any:
    key = ("dev_pack_pad", int(cb), int(cqb), int(expect))
    fn = face._greedy_jits[key] if key in face._greedy_jits else None
    if fn is None:
        xp, n_rows = face._xp, int(cb) * int(cqb)

        def _pack(src: Any, ix2d: Any) -> Any:
            di, si = ix2d[0], ix2d[1]
            oob = xp.int32(n_rows)
            safe_si = xp.clip(si, 0, max(1, int(src.shape[0])) - 1)
            vals = xp.where((si >= 0)[:, None], src[safe_si].astype(xp.float32), xp.zeros((), xp.float32))
            return xp.zeros((n_rows, int(expect)), xp.float32).at[xp.where(di >= 0, di, oob)].set(vals, mode="drop")

        fn = face._jax.jit(_pack, out_shardings=face._shard_b)
        face._greedy_jits[key] = fn
    return fn


def _get_upd_last_pad_fn(face: Any, cb: int, cqb: int, hidden: int, expect: int) -> Any:
    key = ("dev_upd_last_pad", int(cb), int(cqb), int(hidden), int(expect))
    fn = face._greedy_jits[key] if key in face._greedy_jits else None
    if fn is None:
        xp, cb_i, h_i, e_i = face._xp, int(cb), int(hidden), int(expect)

        def _upd(ls: Any, lm: Any, sa: Any, mo: Any, fin2d: Any) -> Tuple[Any, Any]:
            si, ri = fin2d[0], fin2d[1]
            ok = (si >= 0) & (ri >= 0)
            safe_ri = xp.clip(ri, 0, max(1, int(sa.shape[0])) - 1)
            w_si = xp.where(ok, si, xp.int32(cb_i))
            return (
                ls.at[w_si].set(sa[safe_ri].astype(xp.float32), mode="drop"),
                lm.at[w_si].set(mo[safe_ri].astype(xp.float32), mode="drop"),
            )

        fn = face._jax.jit(_upd, out_shardings=(face._repl, face._repl))
        face._greedy_jits[key] = fn
    return fn


def get_single_bridge_fn(face: Any, cb: int, cqb: int, bucket: int, pps: int, *, with_propose: bool) -> Any:
    key = ("mtp_bridge_single", int(cb), int(cqb), int(bucket), int(pps), bool(with_propose))
    fn = face._greedy_jits[key] if key in face._greedy_jits else None
    if fn is None:
        xp, n_ranks = face._xp, int(face._n)
        cb_i, cqb_i, b_i, pp_i = int(cb), int(cqb), int(bucket), int(pps)
        b_loc_c, b_loc_p = cb_i // n_ranks, b_i // n_ranks
        o_kvl_c = 2 * b_loc_c * cqb_i
        o_ql_c = o_kvl_c + b_loc_c
        o_pi_c = o_ql_c + b_loc_c
        o_fl_c = o_pi_c + b_loc_c * pp_i

        def _bridge(samp: Any, mout: Any, meta_c: Any, lm_nk: Any) -> Tuple[Any, Any, Any, Any, Any]:
            m2 = meta_c.reshape(n_ranks, -1)
            kvl_2d = m2[:, o_kvl_c : o_kvl_c + b_loc_c]
            ql_2d = m2[:, o_ql_c : o_ql_c + b_loc_c]
            ql_1d = ql_2d.reshape(cb_i)
            act = ql_1d > 0
            fin_r = xp.clip(xp.arange(cb_i, dtype=xp.int32) * cqb_i + ql_1d - 1, 0, max(1, cb_i * cqb_i) - 1)
            last_s = xp.where(act[:, None], samp[fin_r].astype(xp.float32), xp.float32(0.0))
            last_m = xp.where(act[:, None], mout[fin_r].astype(xp.float32), xp.float32(0.0))
            first_toks = xp.where(
                act,
                mod_sampling.greedy_sample_chunked_jax(last_s, lm_nk).astype(xp.int32),
                xp.int32(0),
            )
            if not with_propose:
                return last_s, last_m, first_toks, xp.zeros((1,), xp.int32), xp.zeros((1,), xp.float32)
            kvl_new = xp.where(act, kvl_2d.reshape(cb_i) + ql_1d, xp.int32(0)).reshape(n_ranks, b_loc_p)
            ql_new = act.astype(xp.int32).reshape(n_ranks, b_loc_p)
            ids_new = first_toks.reshape(n_ranks, b_loc_p)
            pages_c = m2[:, o_pi_c : o_pi_c + b_loc_c * pp_i]
            tail_fl = m2[:, o_fl_c : o_fl_c + 2]
            meta0 = xp.concatenate([ids_new, kvl_new, kvl_new, ql_new, pages_c, tail_fl], axis=1)
            return last_s, last_m, first_toks, meta0, last_m

        out_sh = (face._repl, face._repl, face._repl, face._shard_b, face._shard_b) if with_propose else (face._repl, face._repl, face._repl, face._repl, face._repl)
        fn = face._jax.jit(_bridge, out_shardings=out_sh)
        face._greedy_jits[key] = fn
    return fn


def _get_post_bridge_fn(face: Any, cb: int, bucket: int, pps: int, expect: int, *, with_propose: bool) -> Any:
    key = ("mtp_bridge_post", int(cb), int(bucket), int(pps), int(expect), bool(with_propose))
    fn = face._greedy_jits[key] if key in face._greedy_jits else None
    if fn is None:
        xp, np, n_ranks = face._xp, qbt._np(), int(face._n)
        cb_i, b_i, b_loc = int(cb), int(bucket), int(bucket) // n_ranks
        s_coords = tuple((s // b_loc, s % b_loc) for s in range(cb_i))
        ri_np = np.asarray([rc for rc, _ in s_coords], dtype=np.int32)
        ci_np = np.asarray([cc for _, cc in s_coords], dtype=np.int32)

        def _post(last_s: Any, last_m: Any, meta0_in: Any, lm_nk: Any) -> Tuple[Any, Any, Any]:
            first_toks = mod_sampling.greedy_sample_chunked_jax(last_s, lm_nk).astype(xp.int32)
            if not with_propose:
                return first_toks, xp.zeros((1,), xp.int32), xp.zeros((1,), xp.float32)
            act = xp.asarray([meta0_in[r, 3 * b_loc + c] for r, c in s_coords], dtype=xp.int32) > 0
            inj_toks = xp.where(act, first_toks, xp.int32(0))
            mi = meta0_in.at[xp.asarray(ri_np), xp.asarray(ci_np)].set(inj_toks)
            pad_m = xp.zeros((b_i, int(expect)), xp.float32).at[:cb_i].set(last_m)
            return first_toks, mi, pad_m

        out_sh = (face._repl, face._shard_b, face._shard_b) if with_propose else (face._repl, face._repl, face._repl)
        fn = face._jax.jit(_post, out_shardings=out_sh)
        face._greedy_jits[key] = fn
    return fn


def _pack_chunk_padded(
    face: Any, p_dev: Any, act: Sequence[int], cql: Sequence[int], cqb: int, cb: int,
    offs: Sequence[int], seq_base: Sequence[int], expect: int, src_rows: Optional[Sequence[int]] = None,
) -> Any:
    np = qbt._np()
    ix2d = np.full((2, cb * cqb), -1, np.int32)
    pos = 0
    for j, s in enumerate(act):
        qs, base_s = int(cql[j]), int(seq_base[s]) + int(offs[s])
        for k in range(qs):
            ix2d[0, pos] = j * cqb + k
            ix2d[1, pos] = int(src_rows[base_s + k]) if src_rows is not None else (base_s + k)
            pos += 1
    pk_fn = get_pack_fn(face, cb, cqb, expect)
    return pk_fn(p_dev, face._place_repl(ix2d))


def commit_and_propose_device(
    face: Any,
    accepted_tokens: Sequence[Sequence[int]],
    paired_hiddens: Any,
    block_tables: Sequence[Sequence[int]],
    draft_kv_lens: Sequence[int],
    num_tokens: int,
    *,
    skip_topk: bool = True,
    mm_features: Optional[Sequence[Any]] = None,
    mm_feature_locs: Optional[Sequence[int]] = None,
) -> Tuple[Any, Any, Any, Any]:
    lock = face._pool_lock if "_pool_lock" in dir(face) else contextlib.nullcontext()
    with lock:
        return _commit_and_propose_device_locked(
            face, accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, num_tokens,
            skip_topk=skip_topk, mm_features=mm_features, mm_feature_locs=mm_feature_locs,
        )


def _commit_and_propose_device_locked(
    face: Any,
    accepted_tokens: Sequence[Sequence[int]],
    paired_hiddens: Any,
    block_tables: Sequence[Sequence[int]],
    draft_kv_lens: Sequence[int],
    num_tokens: int,
    *,
    skip_topk: bool = True,
    mm_features: Optional[Sequence[Any]] = None,
    mm_feature_locs: Optional[Sequence[int]] = None,
) -> Tuple[Any, Any, Any, Any]:
    np, jax, xp = qbt._np(), face._jax, face._xp
    if int(num_tokens) < 1:
        raise ValueError("invalid commit_and_propose num_tokens")
    acc, batch, expect, ql, tables, dkl, seqs, seq_base = face._prep_commit(accepted_tokens, block_tables, draft_kv_lens)
    offs, chunk_q = [0] * batch, max(face.q_buckets)
    bucket = face._pick_bucket(batch)
    p_dev, _, src_rows = _prepare_paired_arrays(
        face, paired_hiddens, sum(ql), expect, ValueError, require_device=True, pad_cap=max(sum(ql), bucket * chunk_q),
    )
    kvl_c, steps = [dkl[s] + ql[s] for s in range(batch)], int(num_tokens) - 1
    pps = face._pps_for(kvl_c, steps) if steps > 0 else 0
    is_single_chunk = all(ql[s] <= chunk_q for s in range(batch))
    if is_single_chunk:
        act, cql, cqb, cb, cdkl, ctbl, cpps, id_p, po_p = face._next_commit_chunk(offs, ql, dkl, tables, acc, chunk_q)
        mi_dev = _pack_chunk_padded(face, p_dev, act, cql, cqb, cb, offs, seq_base, expect, src_rows=src_rows)
        mm_emb, mm_msk = face._build_chunk_mm(act, offs, cql, cqb, cb, seq_base, mm_features, mm_feature_locs)
        meta_c_dev = face._put_sharded(face._pack_ranks(cb, cqb, cpps, id_p, po_p, cdkl, cql, ctbl, 0))
        samp, mout, _, _ = face._run(cb, cqb, cpps, meta_c_dev, mi_dev, mm_embeds=mm_emb, mm_mask=mm_msk)
        if cb == bucket and (steps == 0 or cpps == pps):
            br_fn = get_single_bridge_fn(face, cb, cqb, bucket, (pps if steps > 0 else cpps), with_propose=(steps > 0))
            last_s_pad, last_m_pad, first_pad, meta0_dev, m_prop = br_fn(samp, mout, meta_c_dev, face._lm_head_nk)
            last_s_dev, last_m_dev, first_toks = _slice_batch(last_s_pad, batch), _slice_batch(last_m_pad, batch), _slice_batch(first_pad, batch)
            if steps == 0:
                for s in range(batch):
                    seqs[s].kv_len = kvl_c[s]
                    face._record_page_cov(tables[s], dkl[s], ql[s])
                return mtp_mod.MtpRoundResult(last_s_dev, [], last_m_dev, first_toks[:, None], None, kvl_c, hidden_lens=ql, draft_ids_device=first_toks[:, None]), first_toks, None, None
            out = face._exec_propose(bucket, steps, pps, meta0_dev, m_prop, skip_topk, False, include_seed_tok=True)
            draft_ids_dev = _slice_batch(out[0], batch)
            for s in range(batch):
                seqs[s].kv_len = kvl_c[s] + steps
                face._record_page_cov(tables[s], dkl[s], ql[s])
            return mtp_mod.MtpRoundResult(last_s_dev, [], last_m_dev, draft_ids_dev, _slice_batch(out[1], batch), [k + steps for k in kvl_c], hidden_lens=ql, draft_ids_device=draft_ids_dev), first_toks, None, None
        fin_ix = np.full((2, cb), -1, np.int32)
        for j, s in enumerate(act):
            fin_ix[0, j], fin_ix[1, j] = s, j * cqb + cql[j] - 1
        upd_fn = _get_upd_last_pad_fn(face, cb, cqb, int(face.cfg.hidden_size), expect)
        z_s = jax.jit(lambda: xp.zeros((cb, int(face.cfg.hidden_size)), xp.float32), out_shardings=face._repl)()
        z_m = jax.jit(lambda: xp.zeros((cb, expect), xp.float32), out_shardings=face._repl)()
        last_s_pad, last_m_pad = upd_fn(z_s, z_m, samp, mout, face._place_repl(fin_ix))
    else:
        cb = face._pick_bucket(batch)
        last_s_pad = jax.jit(lambda _b=cb, _h=int(face.cfg.hidden_size): xp.zeros((_b, _h), xp.float32), out_shardings=face._repl)()
        last_m_pad = jax.jit(lambda _b=cb, _e=expect: xp.zeros((_b, _e), xp.float32), out_shardings=face._repl)()
        while any(offs[s] < ql[s] for s in range(batch)):
            act, cql, cqb, cb_c, cdkl, ctbl, cpps, id_p, po_p = face._next_commit_chunk(offs, ql, dkl, tables, acc, chunk_q)
            mi_dev = _pack_chunk_padded(face, p_dev, act, cql, cqb, cb_c, offs, seq_base, expect, src_rows=src_rows)
            mm_emb, mm_msk = face._build_chunk_mm(act, offs, cql, cqb, cb_c, seq_base, mm_features, mm_feature_locs)
            samp, mout, _, _ = face._run(cb_c, cqb, cpps, face._pack_ranks(cb_c, cqb, cpps, id_p, po_p, cdkl, cql, ctbl, 0), mi_dev, mm_embeds=mm_emb, mm_mask=mm_msk)
            fin_ix = np.full((2, cb_c), -1, np.int32)
            cnt = 0
            for j, s in enumerate(act):
                offs[s] += cql[j]
                if offs[s] >= ql[s]:
                    fin_ix[0, cnt], fin_ix[1, cnt] = s, j * cqb + cql[j] - 1
                    cnt += 1
            if cnt > 0:
                upd_fn = _get_upd_last_pad_fn(face, cb_c, cqb, int(face.cfg.hidden_size), expect)
                last_s_pad, last_m_pad = upd_fn(last_s_pad, last_m_pad, samp, mout, face._place_repl(fin_ix))
    meta0_dev = face._put_sharded(face._pack_ranks(bucket, 1, pps, [0] * batch, kvl_c, kvl_c, [1] * batch, tables, 0)) if steps > 0 else jax.jit(lambda: xp.zeros((1,), xp.int32), out_shardings=face._repl)()
    post_fn = _get_post_bridge_fn(face, cb, bucket, (pps if steps > 0 else 1), expect, with_propose=(steps > 0))
    first_pad, meta0_inj, m_prop = post_fn(last_s_pad, last_m_pad, meta0_dev, face._lm_head_nk)
    last_s_dev, last_m_dev, first_toks = _slice_batch(last_s_pad, batch), _slice_batch(last_m_pad, batch), _slice_batch(first_pad, batch)
    if steps == 0:
        for s in range(batch):
            seqs[s].kv_len = kvl_c[s]
            face._record_page_cov(tables[s], dkl[s], ql[s])
        return mtp_mod.MtpRoundResult(last_s_dev, [], last_m_dev, first_toks[:, None], None, kvl_c, hidden_lens=ql, draft_ids_device=first_toks[:, None]), first_toks, None, None
    out = face._exec_propose(bucket, steps, pps, meta0_inj, m_prop, skip_topk, False, include_seed_tok=True)
    draft_ids_dev = _slice_batch(out[0], batch)
    for s in range(batch):
        seqs[s].kv_len = kvl_c[s] + steps
        face._record_page_cov(tables[s], dkl[s], ql[s])
    return mtp_mod.MtpRoundResult(last_s_dev, [], last_m_dev, draft_ids_dev, _slice_batch(out[1], batch), [k + steps for k in kvl_c], hidden_lens=ql, draft_ids_device=draft_ids_dev), first_toks, None, None


def resolve_qwen38_lm_head(runner: Any) -> Tuple[Any, Any]:
    if runner._mtp_device_obj is not None:
        repl = runner._mtp_device_obj._repl if "_repl" in dir(runner._mtp_device_obj) else None
        return runner._mtp_device_obj._lm_head_nk, repl
    if runner._decode_rs is not None:
        repl = runner._decode_rs._repl
        if runner._seg_weights is not None and runner._seg_weights.has_lm_head():
            lm_w = runner._lm_head_repl.setdefault(id(repl), runner._decode_rs._put(runner._seg_weights.lm_head(), repl))
            return lm_w, repl
        if runner.qwen38_config is not None and runner.qwen38_config.tie_word_embeddings:
            return runner._decode_rs.embed_bf16(), repl
    if runner._prefill_spmd is not None:
        repl = runner._prefill_spmd._sharding_repl
        if runner._seg_weights is not None and runner._seg_weights.has_lm_head():
            if id(repl) not in runner._lm_head_repl:
                raw_lm = runner._seg_weights.lm_head()
                runner._lm_head_repl[id(repl)] = spmd_mesh.put_host_array_to_global_sharding(
                    runner._prefill_spmd._jax, raw_lm, tuple(raw_lm.shape), repl
                )
            return runner._lm_head_repl[id(repl)], repl
        if runner.qwen38_config is not None and runner.qwen38_config.tie_word_embeddings and runner._prefill_spmd._embed_bf16 is not None:
            return runner._prefill_spmd._embed_bf16, repl
    if runner._seg_weights is not None:
        return runner._seg_weights.lm_head(), None
    raise RuntimeError("Qwen38Runner cannot resolve lm_head weights")


def _select_rows_for_lm_head(sample: Any, inputs: Mapping[str, Any], batch: Any, mode: str) -> Any:
    n_seq = len(batch.seq_lens)
    total_toks = len(batch.token_ids)
    if int(sample.shape[0]) == n_seq:
        return sample
    is_tv = bool(inputs[INPUT_IS_TARGET_VERIFY]) if INPUT_IS_TARGET_VERIFY in inputs else False
    if mode == MODE_PREFILL and not (bool(inputs[INPUT_NEED_ALL_LOGITS]) if INPUT_NEED_ALL_LOGITS in inputs else False) and not is_tv and total_toks > n_seq > 0:
        idx = [int(batch.cu_q[i + 1]) - 1 for i in range(n_seq)]
        if mtp_mod._is_jax_array(sample):
            import jax.numpy as jnp

            return jnp.take(sample, jnp.asarray(idx, dtype=jnp.int32), axis=0)
        np = qbt._np()
        return np.asarray(sample)[np.asarray(idx, dtype=np.int64)]
    if int(sample.shape[0]) > total_toks:
        return sample[:total_toks]
    return sample


def _maybe_update_future_map(runner: Any, sample: Any, inputs: Mapping[str, Any], n_seq: int, mode: str) -> None:
    is_tv = INPUT_IS_TARGET_VERIFY in inputs and bool(inputs[INPUT_IS_TARGET_VERIFY])
    if mode == MODE_DECODE and not is_tv and n_seq > 0 and runner.token_substitutor is not None and runner.token_substitutor.enabled and mtp_mod._is_jax_array(sample) and runner._decode_rs is not None:
        lm_w, _ = resolve_qwen38_lm_head(runner)
        if lm_w is not None and int(sample.shape[0]) >= n_seq:
            lm_placed = lm_w if (runner._mtp_device_obj is not None or id(runner._decode_rs._repl) in runner._lm_head_repl) else runner._decode_rs._put(lm_w, runner._decode_rs._repl)
            eff_bks = tuple(sorted({1, int(runner._decode_rs._n)} | {int(b) for b in (runner.decode_buckets or ()) if int(b) > 0}))
            runner.update_future_map_greedy(
                runner._decode_rs._put(sample, runner._decode_rs._repl),
                lm_placed,
                inputs,
                n_seq,
                sharding_or_device=runner._decode_rs._repl,
                align_hidden=False,
                buckets=eff_bks,
            )


def build_qwen38_step_output(
    runner: Any, out: Any, inputs: Mapping[str, Any], batch: Any, meta: Any, *, capture: bool, mode: str,
) -> Tuple[Any, Any, Any]:
    sample, aux = out if capture else (out, None)
    if aux is not None and tuple(aux.shape)[1] != runner.qwen38_config.hc_dim:
        raise ValueError(f"aux width != {runner.qwen38_config.hc_dim}")
    n_seq, total_toks = len(batch.seq_lens), len(batch.token_ids)
    want_lm = bool(inputs[INPUT_COMPUTE_LM_HEAD]) if INPUT_COMPUTE_LM_HEAD in inputs else False
    want_sampled = bool(inputs[INPUT_RETURN_SAMPLED_TOKENS]) if INPUT_RETURN_SAMPLED_TOKENS in inputs else False
    if want_lm:
        sample_lm = _select_rows_for_lm_head(sample, inputs, batch, mode)
        lm_w, out_sharding = resolve_qwen38_lm_head(runner)
        logits_out = sampled_out = None
        if want_sampled:
            sampled_out = mod_sampling.compiled_greedy_sample_chunked(sample_lm, lm_w, out_sharding=out_sharding)
        else:
            logits_out = mod_sampling.compiled_lm_head_logits(sample_lm, lm_w, out_sharding=out_sharding)
        _maybe_update_future_map(runner, sample, inputs, n_seq, mode)
        fut = runner_base.SampledOutputFuture(
            sample,
            aux,
            logits=logits_out,
            sampled_tokens=sampled_out,
            skip_aux_wire=(bool(inputs[INPUT_CACHE_DEVICE_HIDDEN]) if INPUT_CACHE_DEVICE_HIDDEN in inputs else False),
        )
        return fut, None, meta
    if aux is None:
        sample, meta = runner._slice_last_token(sample, inputs, meta)
    elif mode == MODE_PREFILL and (bool(inputs[INPUT_CACHE_DEVICE_HIDDEN]) if INPUT_CACHE_DEVICE_HIDDEN in inputs else False) and (bool(inputs[INPUT_LAST_TOKEN_ONLY]) if INPUT_LAST_TOKEN_ONLY in inputs else False):
        lt_inputs = {**inputs, INPUT_CAPTURE_AUX_HIDDEN: False} if (INPUT_CAPTURE_AUX_HIDDEN in inputs and inputs[INPUT_CAPTURE_AUX_HIDDEN]) else inputs
        lt_idx = batch_meta.last_token_indices(lt_inputs, total_toks)
        sample, _ = runner._slice_last_token(sample, lt_inputs, meta)
        return DeviceOnlyAuxFuture(sample, aux, lt_idx=lt_idx, total_tokens=total_toks), None, meta
    _maybe_update_future_map(runner, sample, inputs, n_seq, mode)
    return sample, aux, meta
