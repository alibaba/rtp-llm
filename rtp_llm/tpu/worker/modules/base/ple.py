# -*- coding: utf-8 -*-
"""Unified PLE SplitMix64 hashing, mmap lookup, and JAX conv injection (zero top-level jax/numpy)."""
from __future__ import annotations

import math
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base.linear import bf16_dot, merged_linear_bf16
from rtp_llm.tpu.worker.modules.base.norms import grouped_gemma_rms_norm

__all__ = [
    "PLE_HASH_SEED", "PleFaceError", "PleLayerWeights", "PleTableLookup", "batch_ple_hash_ids", "batch_ple_lookup",
    "compute_ngram_ids", "compute_ple_buffers", "gather_ngram_rows", "is_prime",
    "make_mmap_table_lookup", "ngram_hash_ids", "ple_batched_decode_step",
    "ple_halo_cp_forward", "shift_right_ignore_eos",
]


class PleLayerWeights(NamedTuple):
    key_proj: Any
    value_proj: Any
    norm_key: Any
    norm_query: Any
    norm_conv: Any
    conv1d: Any
    kv_proj: Any = None

PLE_HASH_SEED = 1234
_MASK64, _SPLITMIX_GAMMA, _SPLITMIX_M1, _SPLITMIX_M2, _PRIME_1 = (1 << 64) - 1, 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


class PleFaceError(ValueError):
    """PLE contract violation (prefix, table bounds, or shape mismatch)."""


LookupFn = Callable[[Any, Any], Any]


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def is_prime(value: int) -> bool:
    if value < 2 or value % 2 == 0:
        return value == 2
    return all(value % d != 0 for d in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start: int, count_n: int) -> int:
    prime = start
    for _ in range(count_n):
        prime += 1
        while not is_prime(prime):
            prime += 1
    return prime


def compute_ple_buffers(
    ngram_size: int = 3, heads_per_ngram: int = 8, ngram_vocab_size_base: int = 20_000_000,
    make_ngram_vocab_size_divisible_by: int = 128, vocab_size: int = 248_320,
    ple_layer_index: int = 0, seed: int = PLE_HASH_SEED,
) -> Tuple[List[int], List[int], List[int], int]:
    """Compute PLE static hash multipliers, prime moduli, table offsets, and padded vocab."""
    half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = [2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(ngram_size)]
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    moduli, table_offsets, tot = [], [], 0
    for h in range(ngram_heads):
        sz = _find_nth_prime_after(ngram_vocab_size_base - 1, ple_layer_index * ngram_heads + h + 1)
        moduli.append(sz)
        table_offsets.append(tot)
        tot += sz
    return multipliers, moduli, table_offsets, math.ceil(tot / make_ngram_vocab_size_divisible_by) * make_ngram_vocab_size_divisible_by


def _ngram_xor_hash(
    cols: Sequence[Any], multipliers: Sequence[int], head_vocab_sizes: Sequence[int],
    head_offsets: Sequence[int], ngram_size: int, heads_per_ngram: int, np: Any,
) -> Any:
    u32, u64, i64, i32 = np.uint32, np.uint64, np.int64, np.int32
    vocab, offsets, blocks = np.asarray(head_vocab_sizes, dtype=u64), np.asarray(head_offsets, dtype=i64), []
    with np.errstate(over="ignore"):
        mixed = cols[0].astype(u32).astype(u64) * u64(int(multipliers[0]) & _MASK64)
        for ngram in range(2, ngram_size + 1):
            si, ei = (ngram - 2) * heads_per_ngram, (ngram - 1) * heads_per_ngram
            mixed = np.bitwise_xor(mixed, cols[ngram - 1].astype(u32).astype(u64) * u64(int(multipliers[ngram - 1]) & _MASK64))
            blocks.append(((mixed[:, None] % vocab[None, si:ei]).astype(i64) + offsets[None, si:ei]).astype(i32))
    return np.concatenate(blocks, axis=-1)


def shift_right_ignore_eos(history: Any, shift: int, eos_token_id: int) -> Any:
    import numpy as np
    tokens = np.asarray(history)
    if shift == 0:
        return tokens.copy()
    pos = np.arange(tokens.shape[0], dtype=np.int64)
    prev_eos = np.concatenate([np.array([-1], dtype=np.int64), np.maximum.accumulate(np.where(tokens == eos_token_id, pos, -1))[:-1]])
    src = pos - shift
    return np.where((pos - (prev_eos + 1) >= shift) & (src >= 0), tokens[np.maximum(src, 0)], eos_token_id)


def compute_ngram_ids(
    input_ids: Any, eos_token_id: int, multipliers: Sequence[int], head_vocab_sizes: Sequence[int],
    head_offsets: Sequence[int], ngram_size: int, heads_per_ngram: int,
) -> Any:
    """Compute bit-exact PLE n-gram hash IDs ``(T, (n-1)*heads_per_ngram)`` int32."""
    import numpy as np
    ids = np.asarray(input_ids)
    if ids.ndim != 1:
        raise ValueError(f"input_ids must be 1D (T,), got {ids.shape}")
    history = np.concatenate([np.full((ngram_size - 1,), eos_token_id, dtype=ids.dtype), ids])
    shifted = [shift_right_ignore_eos(history, sh, eos_token_id) for sh in range(ngram_size)]
    return _ngram_xor_hash(shifted, multipliers, head_vocab_sizes, head_offsets, ngram_size, heads_per_ngram, np)[ngram_size - 1 :].astype(np.int32)


def _compute_batch_q1_hash_ids(
    meta: Tuple[Any, ...], token_ids: Sequence[int], cu_q: Sequence[int], seq_lens: Sequence[int], slots: Sequence[int], ple_prefix: Any,
) -> Any:
    import numpy as np
    _table, _is_mmap, eos_id, multipliers, vs, offs, ngram_size, heads_per = meta
    n, ng = len(seq_lens), int(ngram_size)
    hist = np.full((n, ng), int(eos_id), dtype=np.uint64)
    hist[:, -1] = [int(token_ids[int(cu_q[s])]) for s in range(n)]
    for s in range(n):
        p = ple_prefix(slots[s], fresh=int(seq_lens[s]) == 0)
        if p is not None and len(p):
            p_arr = np.asarray(p, dtype=np.int64)[-(ng - 1) :]
            ei = np.where(p_arr == eos_id)[0]
            if ei.size:
                p_arr = p_arr[int(ei[-1]) + 1 :]
            if len(p_arr):
                hist[s, ng - 1 - len(p_arr) : ng - 1] = p_arr.astype(np.uint64)
    cols = [hist[:, ng - 1 - k] for k in range(ng)]
    return np.ascontiguousarray(_ngram_xor_hash(cols, multipliers, vs, offs, ng, int(heads_per), np), dtype=np.int32)


def _ple_meta_of(lookup: Any) -> Optional[Tuple[Any, ...]]:
    return lookup._ple_meta if type(lookup) is PleTableLookup else None


def batch_ple_hash_ids(
    lookup: Any, token_ids: Sequence[int], cu_q: Sequence[int], seq_lens: Sequence[int], slots: Sequence[int], ple_prefix: Any,
) -> Any:
    """Compute batch PLE n-gram hash IDs ``(T, ngram_heads)`` int32 without table reads."""
    import numpy as np
    if (meta := _ple_meta_of(lookup)) is None:
        raise RuntimeError("PLE lookup missing _ple_meta for on-device hash IDs")
    n = len(seq_lens)
    if n >= 1 and all(int(cu_q[s + 1]) - int(cu_q[s]) == 1 for s in range(n)):
        return _compute_batch_q1_hash_ids(meta, token_ids, cu_q, seq_lens, slots, ple_prefix)
    _table, _is_mmap, eos_id, multipliers, vs, offs, ngram_size, heads_per = meta
    ng, parts = int(ngram_size), []
    for s in range(n):
        ids = np.asarray(token_ids[int(cu_q[s]) : int(cu_q[s + 1])], dtype=np.int64)
        p = ple_prefix(slots[s], fresh=int(seq_lens[s]) == 0)
        prefix = np.asarray(p, dtype=np.int64).reshape(-1)[-(ng - 1) :] if (p is not None and len(p) > 0) else np.zeros((0,), dtype=np.int64)
        parts.append(compute_ngram_ids(np.concatenate([prefix, ids]), eos_id, multipliers, vs, offs, ng, int(heads_per))[-ids.shape[0] :].astype(np.int32))
    if not parts:
        return np.zeros((0, (ng - 1) * int(heads_per)), dtype=np.int32)
    return np.ascontiguousarray(parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0), dtype=np.int32)


def batch_ple_lookup(
    lookup: Any, token_ids: Sequence[int], cu_q: Sequence[int], seq_lens: Sequence[int], slots: Sequence[int], ple_prefix: Any,
) -> Any:
    """Batch host PLE hash + gather across sequences (single dequant_rows for q==1)."""
    import numpy as np
    n, meta = len(seq_lens), _ple_meta_of(lookup)
    if meta is not None and n > 1 and all(int(cu_q[s + 1]) - int(cu_q[s]) == 1 for s in range(n)):
        table, is_mmap = meta[0], meta[1]
        hids = _compute_batch_q1_hash_ids(meta, token_ids, cu_q, seq_lens, slots, ple_prefix).reshape(-1)
        rows = table.dequant_rows(hids) if is_mmap else np.asarray(table[hids], np.float32)
        return np.ascontiguousarray(rows.reshape(n, -1), dtype=np.float32)
    rows = [np.asarray(lookup(np.asarray(token_ids[int(cu_q[s]) : int(cu_q[s + 1])], dtype=np.int64), ple_prefix(slots[s], fresh=int(seq_lens[s]) == 0)), np.float32) for s in range(n)]
    return rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)


def _clip_prefix(prefix: Optional[Sequence[int]], n_minus_1: int) -> Any:
    import numpy as np
    p = np.asarray(prefix).reshape(-1) if prefix is not None else np.zeros((0,), dtype=np.int64)
    return np.array(p[-n_minus_1:] if len(p) > n_minus_1 else p, dtype=np.int64, copy=True)


def ngram_hash_ids(
    input_ids: Sequence[int], id_prefix: Optional[Sequence[int]], *, eos_token_id: int, multipliers: Sequence[int],
    head_vocab_sizes: Sequence[int], head_offsets: Sequence[int], ngram_size: int, heads_per_ngram: int,
) -> Any:
    import numpy as np
    ids = np.asarray(input_ids)
    if ids.ndim != 1 or ids.shape[0] < 1:
        raise PleFaceError(f"input_ids must be non-empty 1D, got {ids.shape}")
    full = compute_ngram_ids(np.concatenate([_clip_prefix(id_prefix, int(ngram_size) - 1), ids]), eos_token_id, multipliers, head_vocab_sizes, head_offsets, int(ngram_size), int(heads_per_ngram))
    return full[-ids.shape[0] :].astype(np.int32)


def gather_ngram_rows(table: Any, hash_ids: Any) -> Any:
    import numpy as np
    ids = np.asarray(hash_ids)
    if ids.ndim != 2 or ids.shape[0] < 1:
        raise PleFaceError(f"hash_ids must be non-empty 2D (T, heads), got {ids.shape}")
    tbl_rows = np.asarray(table).shape[0]
    if np.any(ids < 0) or np.any(ids >= tbl_rows):
        raise PleFaceError(f"ngram id out of range [0, {tbl_rows})")
    return np.ascontiguousarray(np.asarray(table[ids.reshape(-1)], dtype=np.float32)).reshape(ids.shape[0], -1)


class PleTableLookup:
    """Typed invocable PLE table lookup carrying static ``_ple_meta``."""

    def __init__(
        self, table: Any, is_mmap: bool, *, eos_token_id: int, multipliers: Sequence[int],
        head_vocab_sizes: Sequence[int], head_offsets: Sequence[int], ngram_size: int, heads_per_ngram: int,
    ) -> None:
        self._ple_meta: Tuple[Any, ...] = (
            table, is_mmap, eos_token_id, multipliers, head_vocab_sizes, head_offsets, ngram_size, heads_per_ngram,
        )

    def __call__(self, ids: Any, prefix: Any) -> Any:
        table, is_mmap, eos_token_id, multipliers, head_vocab_sizes, head_offsets, ngram_size, heads_per_ngram = self._ple_meta
        hids = ngram_hash_ids(
            ids, prefix, eos_token_id=eos_token_id, multipliers=multipliers,
            head_vocab_sizes=head_vocab_sizes, head_offsets=head_offsets,
            ngram_size=ngram_size, heads_per_ngram=heads_per_ngram,
        )
        if not is_mmap:
            return gather_ngram_rows(table, hids)
        import numpy as np
        return np.ascontiguousarray(table.dequant_rows(np.asarray(hids).reshape(-1)).reshape(hids.shape[0], -1), dtype=np.float32)


def _make_lookup(
    table: Any, is_mmap: bool, *, eos_token_id: int, multipliers: Sequence[int],
    head_vocab_sizes: Sequence[int], head_offsets: Sequence[int], ngram_size: int, heads_per_ngram: int,
) -> PleTableLookup:
    return PleTableLookup(
        table, is_mmap, eos_token_id=eos_token_id, multipliers=multipliers,
        head_vocab_sizes=head_vocab_sizes, head_offsets=head_offsets,
        ngram_size=ngram_size, heads_per_ngram=heads_per_ngram,
    )


def make_mmap_table_lookup(
    table: Any, *, eos_token_id: int, multipliers: Sequence[int], head_vocab_sizes: Sequence[int],
    head_offsets: Sequence[int], ngram_size: int, heads_per_ngram: int,
) -> PleTableLookup:
    return _make_lookup(table, True, eos_token_id=eos_token_id, multipliers=multipliers, head_vocab_sizes=head_vocab_sizes, head_offsets=head_offsets, ngram_size=ngram_size, heads_per_ngram=heads_per_ngram)


def _conv1d_silu_body(jnp: Any, full_x: Any, full_sid: Any, full_val: Any, sid: Any, valid: Any, w2: Any, t: int, ker: int, dd: int) -> Any:
    f32 = jnp.float32
    acc = jnp.zeros((t, int(w2.shape[0])), f32)
    for j in range(ker):
        sl = slice(j * dd, j * dd + t)
        ok = full_val[sl] & (full_sid[sl] == sid) & valid
        acc = acc + jnp.where(ok[:, None], full_x[sl].astype(f32), f32(0.0)) * w2[:, j][None, :]
    return jnp.where(valid[:, None], acc / (f32(1.0) + jnp.exp(-acc)), f32(0.0))


def _dilated_conv1d_silu(
    jnp: Any, x_t_ch: Any, w_ch_k: Any, valid: Any, starts: Any, *, dilation: int = 1, init_st: Any = None, seq_id: Any = None,
) -> Tuple[Any, Any]:
    f32, i32 = jnp.float32, jnp.int32
    t, ch, ker, dd = int(x_t_ch.shape[0]), int(x_t_ch.shape[1]), int(w_ch_k.shape[1]), int(dilation)
    st_len, w2 = (ker - 1) * dd, jnp.asarray(w_ch_k, f32)
    sid = jnp.cumsum(starts.astype(i32)) if seq_id is None else seq_id
    if st_len <= 0:
        acc = jnp.where(valid[:, None], jnp.asarray(x_t_ch, f32) * w2[:, 0][None, :], f32(0.0))
        return (acc / (f32(1.0) + jnp.exp(-acc))).astype(x_t_ch.dtype), jnp.zeros((ch, 0), f32)
    act_dt = x_t_ch.dtype
    st0 = jnp.zeros((st_len, ch), act_dt) if init_st is None else jnp.asarray(init_st, act_dt).reshape(ch, st_len).T
    full_x = jnp.concatenate([st0, jnp.asarray(x_t_ch, act_dt)], axis=0)
    full_sid = jnp.concatenate([jnp.zeros((st_len,), i32), sid], axis=0)
    full_val = jnp.concatenate([jnp.full((st_len,), init_st is not None, jnp.bool_), valid], axis=0)
    y = _conv1d_silu_body(jnp, full_x, full_sid, full_val, sid, valid, w2, t, ker, dd)
    last_idx = jnp.where(valid, jnp.arange(t, dtype=i32), i32(-1)).max()
    has_any = last_idx >= 0
    r_idx = jnp.where(has_any, last_idx + i32(1), i32(0)) + jnp.arange(st_len, dtype=i32)
    last_sid = full_sid[jnp.where(has_any, last_idx + i32(st_len), i32(0))]
    gathered = jnp.where((has_any & full_val[r_idx] & (full_sid[r_idx] == last_sid))[:, None], full_x[r_idx].astype(f32), f32(0.0))
    return y.astype(act_dt), jnp.where(has_any, gathered, st0.astype(f32)).T


def _ple_gated_value(jnp: Any, lax: Any, w_ple: PleLayerWeights, h: Any, ef: Any, hidden: int, hc: int) -> Tuple[Any, Any]:
    f32 = jnp.float32
    if (kv_proj := w_ple.kv_proj) is not None:
        key_flat, value = merged_linear_bf16(ef, kv_proj, (int(w_ple.key_proj.shape[0]), int(w_ple.value_proj.shape[0])), lax=lax, jnp=jnp)
    else:
        key_flat, value = bf16_dot(ef, w_ple.key_proj, lax=lax, jnp=jnp), bf16_dot(ef, w_ple.value_proj, lax=lax, jnp=jnp)
    t_len = int(h.shape[0])
    key = grouped_gemma_rms_norm(key_flat, w_ple.norm_key, hidden, jnp=jnp, lax=lax).reshape(t_len, hc, hidden)
    query = grouped_gemma_rms_norm(h, w_ple.norm_query, hidden, jnp=jnp, lax=lax).reshape(t_len, hc, hidden)
    dot = jnp.sum(key * query, axis=-1, keepdims=True) * f32(hidden ** -0.5)
    g = jnp.sign(dot) * jnp.sqrt(jnp.maximum(jnp.abs(dot), f32(1e-6)))
    gated = ((f32(1.0) / (f32(1.0) + jnp.exp(-g))) * value.astype(f32)[:, None, :]).reshape(t_len, hc * hidden)
    return gated, grouped_gemma_rms_norm(gated, w_ple.norm_conv, hidden, jnp=jnp, lax=lax)


def ple_halo_cp_forward(
    jnp: Any, lax: Any, cfg: Any, w_ple: PleLayerWeights, h_loc: Any, ple_loc: Any, valid_loc: Any, starts_loc: Any, *,
    cp_axis: Optional[str] = None, cp_size: int = 1, ple_scale: float = 1.0, conv_init: Any = None,
) -> Tuple[Any, Any]:
    """Token-local BF16 PLE + vectorized dilated conv with O(st_len) CP halo and prefix continuation."""
    f32, i32 = jnp.float32, jnp.int32
    hidden, hc, t_l = int(cfg.hidden_size), int(cfg.hc_count), int(h_loc.shape[0])
    act_dt = jnp.bfloat16 if jnp.asarray(w_ple.key_proj).dtype != f32 else f32
    ple_dt = ple_loc.dtype
    if ple_dt == jnp.uint8:
        ef = lax.bitcast_convert_type(ple_loc, jnp.float8_e4m3fn).astype(act_dt) * jnp.asarray(ple_scale, act_dt)
    elif ple_dt == jnp.uint16:
        ef = lax.bitcast_convert_type(ple_loc, jnp.bfloat16).astype(act_dt)
    else:
        ef = jnp.asarray(ple_loc, act_dt)
    gated, gated_norm = _ple_gated_value(jnp, lax, w_ple, h_loc, ef, hidden, hc)
    dd = int(cfg.ple_conv_dilation)
    kk, st_len = int(cfg.ple_conv_kernel_size), int(cfg.ple_conv_state_len)
    wconv = jnp.asarray(w_ple.conv1d, f32).reshape(hc * hidden, kk)
    if cp_size > 1 and cp_axis is not None and st_len > 0:
        rank = lax.axis_index(cp_axis)
        ag = lambda a: lax.all_gather(a, cp_axis, axis=0, tiled=True)
        if t_l < st_len:
            s_all = ag(starts_loc)
            c_init = jnp.where(~s_all[0], jnp.asarray(conv_init, f32), jnp.zeros_like(conv_init, f32)) if conv_init is not None else None
            yv_all, st_final = _dilated_conv1d_silu(jnp, ag(gated_norm), wconv, ag(valid_loc), s_all, dilation=dd, init_st=c_init)
            return gated + lax.dynamic_slice(yv_all, (rank * i32(t_l), 0), (t_l, hc * hidden)), st_final
        sid_loc = lax.dynamic_slice(jnp.cumsum(ag(starts_loc).astype(i32)), (rank * i32(t_l),), (t_l,))
        halo_x, halo_sid, halo_val = lax.ppermute((gated_norm[-st_len:], sid_loc[-st_len:], valid_loc[-st_len:]), cp_axis, [(i, (i + 1) % int(cp_size)) for i in range(int(cp_size))])
        not_r0 = rank > i32(0)
        g_dt = gated_norm.dtype
        if conv_init is not None:
            is_cont0 = (rank == i32(0)) & (~starts_loc[0])
            hx = jnp.where(not_r0, halo_x, jnp.where(is_cont0, jnp.asarray(conv_init, g_dt).T, jnp.zeros((), g_dt)))
            hsid = jnp.where(not_r0, halo_sid, jnp.where(is_cont0, sid_loc[0], i32(-1)))
            hval = jnp.where(not_r0, halo_val, jnp.where(is_cont0, jnp.bool_(True), jnp.bool_(False)))
        else:
            hx = jnp.where(not_r0, halo_x, jnp.zeros((), g_dt))
            hsid = jnp.where(not_r0, halo_sid, i32(-1))
            hval = jnp.where(not_r0, halo_val, jnp.bool_(False))
        full_x = jnp.concatenate([hx, gated_norm], axis=0)
        full_sid = jnp.concatenate([hsid, sid_loc], axis=0)
        full_val = jnp.concatenate([hval, valid_loc], axis=0)
        yv = _conv1d_silu_body(jnp, full_x, full_sid, full_val, sid_loc, valid_loc, wconv, t_l, kk, dd)
        last_g = jnp.where(ag(valid_loc), jnp.arange(int(cp_size) * t_l, dtype=i32), i32(-1)).max()
        last_rank = jnp.where(last_g >= 0, last_g // i32(t_l), i32(0))
        local_last = jnp.where(rank == last_rank, last_g - rank * i32(t_l), i32(-1))
        has_any = local_last >= 0
        r_idx = jnp.where(has_any, local_last + i32(1), i32(0)) + jnp.arange(st_len, dtype=i32)
        lsid = full_sid[jnp.where(has_any, local_last + i32(st_len), i32(0))]
        ok_st = has_any & full_val[r_idx] & (full_sid[r_idx] == lsid)
        cand_st = jnp.where(rank == last_rank, jnp.where(ok_st[:, None], full_x[r_idx].astype(f32), f32(0.0)), f32(0.0))
        return gated + yv, lax.psum(cand_st, cp_axis).T
    c_init = jnp.where(~starts_loc[0], jnp.asarray(conv_init, f32), jnp.zeros_like(conv_init, f32)) if conv_init is not None else None
    yv, st_final = _dilated_conv1d_silu(jnp, gated_norm, wconv, valid_loc, starts_loc, dilation=dd, init_st=c_init)
    return gated + yv, st_final


def ple_batched_decode_step(
    jnp: Any, lax: Any, cfg: Any, w_ple: PleLayerWeights, h: Any, embeds: Any, conv_pool: Any, slots: Any, *, b: int, q: int,
) -> Tuple[Any, Any]:
    """Batched decode/verify PLE gated value + dilated conv state update."""
    f32, bf16 = jnp.float32, jnp.bfloat16
    hidden, hc = int(cfg.hidden_size), int(cfg.hc_count)
    gated, gated_norm_2d = _ple_gated_value(jnp, lax, w_ple, h, jnp.asarray(embeds, bf16), hidden, hc)
    gated_norm = gated_norm_2d.reshape(b, q, hc * hidden)
    kk, dd, st_len = int(cfg.ple_conv_kernel_size), int(cfg.ple_conv_dilation), int(cfg.ple_conv_state_len)
    wconv = jnp.asarray(w_ple.conv1d, f32).reshape(hc * hidden, kk)
    st = conv_pool[slots].swapaxes(1, 2).astype(bf16) if st_len > 0 else jnp.zeros((b, 0, hc * hidden), bf16)
    full, acc = jnp.concatenate([st, gated_norm], axis=1), jnp.zeros((b, q, hc * hidden), f32)
    for j in range(kk):
        acc = acc + full[:, j * dd : j * dd + q, :].astype(f32) * wconv[:, j][None, None, :]
    yv = acc / (f32(1.0) + jnp.exp(-acc))
    conv_next = conv_pool.at[slots].set(full[:, -st_len:, :].swapaxes(1, 2).astype(conv_pool.dtype)) if st_len > 0 else conv_pool
    return (jnp.asarray(h, f32) + gated + yv.reshape(b * q, hc * hidden)).astype(f32), conv_next
