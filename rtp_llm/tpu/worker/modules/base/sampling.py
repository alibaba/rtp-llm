# -*- coding: utf-8 -*-
"""Compiled static-graph TPU/JAX samplers (chunked greedy, top-k/top-p/temperature, spec verify)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import aot_compile

__all__ = [
    "DEFAULT_SAMPLE_BUCKETS", "aligned_row_sharding", "compiled_gather_rows_bucketed", "compiled_greedy_sample_chunked",
    "compiled_lm_head_logits", "compiled_sample_tokens", "compiled_spec_verify_accept",
    "greedy_sample_chunked_jax", "reset_sampling_compile_cache", "sample_tokens_jax",
    "spec_verify_accept_jax",
]
DEFAULT_SAMPLE_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 40, 64, 80, 96, 128, 256)
_COMPILED_CACHE: Dict[Any, Any] = {}
_AUX_JIT_CACHE: Dict[Any, Any] = {}


def reset_sampling_compile_cache() -> None:
    _COMPILED_CACHE.clear()
    _AUX_JIT_CACHE.clear()


def _is_jax_array(x: Any) -> bool:
    mod = type(x).__module__
    return mod.startswith("jax") or mod.startswith("jaxlib")


def _pick_bucket(n: int, buckets: Sequence[int]) -> int:
    for b in sorted(int(v) for v in buckets if int(v) > 0):
        if b >= n:
            return b
    p = 1
    while p < n:
        p <<= 1
    return p


def _sharding_key(sh: Any) -> Any:
    if sh is None:
        return None
    d = dir(sh)
    if "mesh" in d and "spec" in d:
        m = sh.mesh
        return ("ns", tuple(m.axis_names), tuple(int(m.shape[a]) for a in m.axis_names), tuple(int(x.id) for x in m.devices.flat), tuple(sh.spec))
    if "id" in d and "platform" in d:
        return ("dev", int(sh.id), str(sh.platform))
    if "device_set" in d:
        return ("ds", tuple(sorted(int(x.id) for x in sh.device_set)))
    return repr(sh)


def _sampling_step_jit(jax: Any, *, out_sharding: Any = None) -> Any:
    opts = aot_compile.get_sampling_compiler_options(str(jax.default_backend()))
    return aot_compile.step_jit(
        jax,
        extra_compiler_options=opts,
        **({"out_shardings": out_sharding} if out_sharding is not None else {}),
    )


def aligned_row_sharding(jax: Any, sh: Any, n_rows: int) -> Any:
    """Return canonical row-aligned sharding, collapsing indivisible leading axes to ``P()``."""
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    sh_tgt = sh if spmd_mesh.is_sharding_target(sh) else None
    if type(sh_tgt).__name__ == "NamedSharding" and len(sh_tgt.spec) > 0 and sh_tgt.spec[0] is not None:
        ax0 = sh_tgt.spec[0]
        div0 = 1
        for a in ((ax0,) if type(ax0) is str else tuple(ax0)):
            div0 *= int(sh_tgt.mesh.shape[a])
        if div0 > 1 and int(n_rows) % div0 != 0:
            tail_spec = sh_tgt.spec[1:]
            spec = jax.sharding.PartitionSpec() if all(p is None for p in tail_spec) else jax.sharding.PartitionSpec(None, *tail_spec)
            return jax.sharding.NamedSharding(sh_tgt.mesh, spec)
    return sh_tgt


def _prep_2d_padded(jax: Any, x: Any, hidden: int, target_rows: int, *, out_sharding: Any = None) -> Any:
    if x.ndim == 2 and int(x.shape[0]) == target_rows and int(x.shape[1]) == hidden:
        return x
    sh = x.sharding if "sharding" in dir(x) else None
    eff_out = out_sharding if out_sharding is not None else aligned_row_sharding(jax, sh, target_rows)
    ck = ("prep2d", tuple(int(d) for d in x.shape), x.dtype, hidden, target_rows, _sharding_key(sh), _sharding_key(eff_out))
    if ck not in _AUX_JIT_CACHE:
        import jax.numpy as jnp

        def _prep2d_fn(a: Any, _h: int = hidden, _tr: int = target_rows) -> Any:
            r2 = a.reshape(-1, _h)
            return jnp.pad(r2, ((0, _tr - int(a.size // _h)), (0, 0))) if _tr > int(a.size // _h) else r2

        jkw: Dict[str, Any] = {"out_shardings": eff_out} if eff_out is not None else {}
        _AUX_JIT_CACHE[ck] = jax.jit(_prep2d_fn, **jkw)
    return _AUX_JIT_CACHE[ck](x)


def _slice_rows(jax: Any, x: Any, n_rows: int, *, out_sharding: Any = None) -> Any:
    sh = x.sharding if "sharding" in dir(x) else None
    eff_out = out_sharding if out_sharding is not None else aligned_row_sharding(jax, sh, n_rows)
    if int(x.shape[0]) == n_rows and (eff_out is None or sh == eff_out):
        return x
    ck = ("slice", int(x.shape[0]), n_rows, tuple(int(d) for d in x.shape[1:]), x.dtype, _sharding_key(sh), _sharding_key(eff_out))
    if ck not in _AUX_JIT_CACHE:
        def _slice_rows_fn(a: Any, _n: int = int(n_rows)) -> Any:
            return a[:_n]

        jkw: Dict[str, Any] = {"out_shardings": eff_out} if eff_out is not None else {}
        _AUX_JIT_CACHE[ck] = jax.jit(_slice_rows_fn, **jkw)
    return _AUX_JIT_CACHE[ck](x)


def _replicated_sharding_for(jax: Any, arr: Any, out_sharding: Any) -> Any:
    sh = arr.sharding if "sharding" in dir(arr) else out_sharding
    if sh is not None and "mesh" in dir(sh):
        from jax.sharding import NamedSharding, PartitionSpec as P
        return NamedSharding(sh.mesh, P())
    return out_sharding if out_sharding is not None else sh


def compiled_gather_rows_bucketed(
    hiddens: Any,
    indices: Any,
    *,
    buckets: Sequence[int] = DEFAULT_SAMPLE_BUCKETS,
    out_sharding: Any = None,
    return_count: bool = False,
) -> Any:
    """Gather rows ``hiddens[indices]`` padded to a static bucket with zero runtime recompiles."""
    import numpy as np

    idx_np = np.asarray(indices, dtype=np.int32).reshape(-1)
    n_rows = int(idx_np.shape[0])
    b_samp = _pick_bucket(max(1, n_rows), buckets)
    if not _is_jax_array(hiddens):
        arr = np.asarray(hiddens)
        if n_rows == b_samp == int(arr.shape[0]) and idx_np.tolist() == list(range(n_rows)):
            return (arr, n_rows) if return_count else arr
        out = np.zeros((b_samp, int(arr.shape[1])), dtype=arr.dtype)
        if n_rows > 0:
            out[:n_rows] = arr[idx_np]
        return (out, n_rows) if return_count else out
    import jax
    import jax.numpy as jnp

    h_arr = jnp.asarray(hiddens)
    in_shp = tuple(int(d) for d in h_arr.shape)
    in_sh = h_arr.sharding if "sharding" in dir(h_arr) else None
    tgt_sh = aligned_row_sharding(jax, in_sh, b_samp) if out_sharding is None else out_sharding
    if n_rows == b_samp == in_shp[0] and idx_np.tolist() == list(range(n_rows)) and (out_sharding is None or in_sh == tgt_sh):
        return (h_arr, n_rows) if return_count else h_arr
    pad_idx = np.zeros((b_samp,), dtype=np.int32)
    if n_rows > 0:
        pad_idx[:n_rows] = np.clip(idx_np, 0, max(0, in_shp[0] - 1))
    idx_sh = _replicated_sharding_for(jax, h_arr, out_sharding)
    idx_dev = jax.device_put(pad_idx, idx_sh) if idx_sh is not None else jnp.asarray(pad_idx, dtype=jnp.int32)
    ck = ("gather_rows", in_shp, h_arr.dtype, _sharding_key(in_sh), int(b_samp), _sharding_key(tgt_sh))
    if ck not in _AUX_JIT_CACHE:
        _AUX_JIT_CACHE[ck] = _sampling_step_jit(jax, out_sharding=tgt_sh)(lambda a, ix: a[ix])
    gathered = _AUX_JIT_CACHE[ck](h_arr, idx_dev)
    return (gathered, n_rows) if return_count else gathered


def _decode_lm_chunk(blk: Any, is_u16: bool, jnp: Any, lax: Any) -> Any:
    return lax.bitcast_convert_type(blk, jnp.bfloat16).astype(jnp.float32) if is_u16 else blk.astype(jnp.float32)


def _lm_logits(x: Any, blk: Any, is_u16: bool, jnp: Any, lax: Any) -> Any:
    if is_u16 or blk.dtype == jnp.bfloat16:
        w = lax.bitcast_convert_type(blk, jnp.bfloat16) if is_u16 else blk
        return lax.dot_general(x.astype(jnp.bfloat16), w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    return lax.dot_general(x.astype(jnp.float32), blk.astype(jnp.float32), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)


def greedy_sample_chunked_jax(hiddens: Any, lm_head: Any, *, chunk_rows: int = 4096) -> Any:
    """Pure-JAX ``lax.fori_loop`` chunked greedy argmax over ``lm_head`` ``[V, H]`` (usable inside JIT)."""
    import jax.lax as lax, jax.numpy as jnp
    lm = jnp.asarray(lm_head)
    vocab, hidden = int(lm.shape[0]), int(lm.shape[1])
    is_u16 = lm.dtype == jnp.uint16
    x_dt = jnp.bfloat16 if (is_u16 or lm.dtype == jnp.bfloat16) else jnp.float32
    step, x = max(1, min(int(chunk_rows), vocab)), jnp.asarray(hiddens, dtype=x_dt).reshape(-1, hidden)
    n_rows, n_chunks = int(x.shape[0]), (vocab + step - 1) // step
    r_idx = jnp.arange(n_rows, dtype=jnp.int32)
    init = (jnp.full((n_rows,), -jnp.inf, jnp.float32), jnp.zeros((n_rows,), jnp.int32))

    def _body(ci: Any, st: Tuple[Any, Any]) -> Tuple[Any, Any]:
        bv, bi = st
        r0 = jnp.minimum(ci * jnp.int32(step), jnp.int32(vocab - step))
        lg = _lm_logits(x, lax.dynamic_slice_in_dim(lm, r0, step, axis=0), is_u16, jnp, lax)
        idx = jnp.argmax(lg, axis=-1).astype(jnp.int32)
        vals = lg[r_idx, idx]
        take = vals > bv
        return jnp.where(take, vals, bv), jnp.where(take, idx + r0, bi)

    return lax.fori_loop(0, n_chunks, _body, init)[1]


def _host_greedy_chunked_np(hiddens: Any, lm_head: Any, chunk_rows: int) -> Any:
    import numpy as np
    from rtp_llm.tpu.worker.runtime import bf16_wire
    lm = np.asarray(lm_head)
    if lm.ndim != 2:
        raise ValueError(f"lm_head must be 2D [V, H], got {lm.shape}")
    vocab, hidden = int(lm.shape[0]), int(lm.shape[1])
    x = np.asarray(hiddens, dtype=np.float32).reshape(-1, hidden)
    n_rows, is_u16 = int(x.shape[0]), lm.dtype == np.uint16
    bv = np.full((n_rows,), -np.inf, np.float32)
    bi = np.zeros((n_rows,), np.int32)
    r_idx = np.arange(n_rows, dtype=np.int32)
    for r0 in range(0, vocab, chunk_rows):
        blk = lm[r0 : min(vocab, r0 + chunk_rows)]
        lg = x @ (bf16_wire.bf16_u16_to_f32(blk) if is_u16 else blk.astype(np.float32)).T
        idx = np.argmax(lg, axis=-1).astype(np.int32)
        vals = lg[r_idx, idx]
        take = vals > bv
        bv = np.where(take, vals, bv)
        bi = np.where(take, idx + np.int32(r0), bi)
    return bi


def compiled_greedy_sample_chunked(
    hiddens: Any, lm_head: Any, *, chunk_rows: int = 4096, buckets: Sequence[int] = DEFAULT_SAMPLE_BUCKETS,
    out_sharding: Any = None, return_bucketed: bool = False,
) -> Any:
    """Static-graph compiled chunked greedy sampler (pure-NumPy fallback ONLY for host ndarrays)."""
    step = int(chunk_rows)
    if step < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows!r}")
    if not (_is_jax_array(lm_head) or _is_jax_array(hiddens)):
        return _host_greedy_chunked_np(hiddens, lm_head, step)
    import jax, jax.numpy as jnp
    lm, h_arr = jnp.asarray(lm_head), jnp.asarray(hiddens)
    if lm.ndim != 2:
        raise ValueError(f"lm_head must be 2D [V, H], got {lm.shape}")
    vocab, hidden = int(lm.shape[0]), int(lm.shape[1])
    n_rows = 1 if h_arr.ndim == 1 else int(h_arr.size // hidden)
    bucket = _pick_bucket(n_rows, buckets)
    ck = ("greedy_chunked", bucket, vocab, hidden, lm.dtype, h_arr.dtype, step, _sharding_key(out_sharding))
    if ck not in _COMPILED_CACHE:
        _COMPILED_CACHE[ck] = _sampling_step_jit(jax, out_sharding=out_sharding)(
            lambda x, w, _s=step: greedy_sample_chunked_jax(x, w, chunk_rows=_s)
        )
    res_b = _COMPILED_CACHE[ck](_prep_2d_padded(jax, h_arr, hidden, bucket), lm)
    return res_b if return_bucketed else _slice_rows(jax, res_b, n_rows)


def _apply_top_p_cat(vals: Any, idxs: Optional[Any], top_p: float, subkey: Any, jax: Any, jnp: Any) -> Any:
    if 0.0 < top_p < 1.0:
        probs = jax.nn.softmax(vals, axis=-1)
        vals = jnp.where(((jnp.cumsum(probs, axis=-1) - probs) < jnp.float32(top_p)).at[..., 0].set(True), vals, jnp.float32(-1e30))
    pick = jax.random.categorical(subkey, vals, axis=-1).astype(jnp.int32)
    return pick if idxs is None else jnp.take_along_axis(idxs, pick[..., None], axis=-1)[..., 0].astype(jnp.int32)


def _sample_from_logits_jax(logits: Any, temperature: float, top_k: int, top_p: float, rng_key: Any) -> Tuple[Any, Any]:
    import jax, jax.lax as lax, jax.numpy as jnp
    lg = jnp.asarray(logits, dtype=jnp.float32)
    next_key, subkey = jax.random.split(rng_key)
    if temperature <= 0.0:
        return jnp.argmax(lg, axis=-1).astype(jnp.int32), next_key
    scaled, vocab = lg / jnp.float32(temperature), int(lg.shape[-1])
    if 0 < int(top_k) < vocab:
        vals, idxs = lax.top_k(scaled, int(top_k))
        return _apply_top_p_cat(vals, idxs, top_p, subkey, jax, jnp), next_key
    if 0.0 < top_p < 1.0:
        order = jnp.argsort(-scaled, axis=-1)
        return _apply_top_p_cat(jnp.take_along_axis(scaled, order, axis=-1), order, top_p, subkey, jax, jnp), next_key
    return jax.random.categorical(subkey, scaled, axis=-1).astype(jnp.int32), next_key


def _chunked_topk_logits_jax(hiddens: Any, lm_head: Any, k: int, chunk_rows: int) -> Tuple[Any, Any]:
    import jax.lax as lax, jax.numpy as jnp
    lm = jnp.asarray(lm_head)
    vocab, hidden = int(lm.shape[0]), int(lm.shape[1])
    step = max(k, min(int(chunk_rows), vocab))
    is_u16 = lm.dtype == jnp.uint16
    x = jnp.asarray(hiddens, dtype=(jnp.bfloat16 if (is_u16 or lm.dtype == jnp.bfloat16) else jnp.float32)).reshape(-1, hidden)
    n_rows, n_chunks = int(x.shape[0]), (vocab + step - 1) // step
    init = (jnp.full((n_rows, k), -jnp.inf, jnp.float32), jnp.full((n_rows, k), -1, jnp.int32))

    def _body(ci: Any, st: Tuple[Any, Any]) -> Tuple[Any, Any]:
        tv, ti = st
        raw_r0 = ci * jnp.int32(step)
        r0 = jnp.minimum(raw_r0, jnp.int32(vocab - step))
        lg = jnp.where(
            ((r0 + jnp.arange(step, dtype=jnp.int32)) >= raw_r0)[None, :],
            _lm_logits(x, lax.dynamic_slice_in_dim(lm, r0, step, axis=0), is_u16, jnp, lax),
            jnp.float32(-jnp.inf),
        )
        cv, cl = lax.top_k(lg, k)
        nv, sel = lax.top_k(jnp.concatenate([tv, cv], axis=-1), k)
        return nv, jnp.take_along_axis(jnp.concatenate([ti, cl.astype(jnp.int32) + r0], axis=-1), sel, axis=-1)

    return lax.fori_loop(0, n_chunks, _body, init)


def sample_tokens_jax(
    hiddens_or_logits: Any, lm_head: Any = None, *, temperature: float = 1.0, top_k: int = 0,
    top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096,
) -> Tuple[Any, Any]:
    """Pure-JAX stochastic/greedy token sampler with threaded PRNG key (usable inside JIT)."""
    import jax, jax.lax as lax, jax.numpy as jnp
    key, temp = (jax.random.PRNGKey(0) if rng_key is None else rng_key), float(temperature)
    if lm_head is None:
        return _sample_from_logits_jax(hiddens_or_logits, temp, int(top_k), float(top_p), key)
    if temp <= 0.0:
        return greedy_sample_chunked_jax(hiddens_or_logits, lm_head, chunk_rows=chunk_rows), jax.random.split(key)[0]
    lm = jnp.asarray(lm_head)
    vocab, hidden = int(lm.shape[0]), int(lm.shape[1])
    if 0 < int(top_k) < vocab:
        tv, ti = _chunked_topk_logits_jax(hiddens_or_logits, lm, int(top_k), int(chunk_rows))
        nk, sk = jax.random.split(key)
        return _apply_top_p_cat(tv / jnp.float32(temp), ti, float(top_p), sk, jax, jnp), nk
    logits = _lm_logits(jnp.asarray(hiddens_or_logits).reshape(-1, hidden), lm, lm.dtype == jnp.uint16, jnp, lax)
    return _sample_from_logits_jax(logits, temp, 0, float(top_p), key)


def compiled_sample_tokens(
    hiddens_or_logits: Any, lm_head: Any = None, *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
    rng_key: Any = None, chunk_rows: int = 4096, buckets: Sequence[int] = DEFAULT_SAMPLE_BUCKETS,
    out_sharding: Any = None, return_bucketed: bool = False,
) -> Tuple[Any, Any]:
    """Static-graph compiled temperature + top-k + top-p + categorical sampler with threaded PRNG key."""
    if not _is_jax_array(hiddens_or_logits) and (lm_head is None or not _is_jax_array(lm_head)):
        import numpy as np
        arr = np.asarray(hiddens_or_logits, dtype=np.float32)
        if lm_head is not None:
            if float(temperature) <= 0.0:
                return _host_greedy_chunked_np(arr, lm_head, int(chunk_rows)), rng_key
            from rtp_llm.tpu.worker.runtime import bf16_wire
            lm = np.asarray(lm_head)
            arr = arr.reshape(-1, int(lm.shape[1])) @ (bf16_wire.bf16_u16_to_f32(lm) if lm.dtype == np.uint16 else lm.astype(np.float32)).T
        if float(temperature) <= 0.0:
            return np.argmax(arr, axis=-1).astype(np.int32), rng_key
        sc = arr / np.float32(temperature)
        ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
        pr = ex / np.sum(ex, axis=-1, keepdims=True)
        rng = np.random.default_rng(0 if rng_key is None else int(rng_key))
        return np.asarray([int(rng.choice(pr.shape[-1], p=pr[i])) for i in range(pr.shape[0])], np.int32), (1 if rng_key is None else int(rng_key) + 1)
    import jax, jax.numpy as jnp
    x, lm = jnp.asarray(hiddens_or_logits), (None if lm_head is None else jnp.asarray(lm_head))
    feat = int(x.shape[-1])
    n_rows = 1 if x.ndim == 1 else int(x.size // feat)
    bucket, has_rk = _pick_bucket(n_rows, buckets), rng_key is not None
    ck = (
        "sample", bucket, feat, x.dtype, (None if lm is None else (int(lm.shape[0]), lm.dtype)),
        round(float(temperature), 6), int(top_k), round(float(top_p), 6), int(chunk_rows), has_rk,
        _sharding_key(out_sharding),
    )
    if ck not in _COMPILED_CACHE:
        sjit = _sampling_step_jit(jax, out_sharding=(out_sharding, None) if out_sharding is not None else None)
        tv, kv, pv, cv = float(temperature), int(top_k), float(top_p), int(chunk_rows)
        if lm is None:
            body = (lambda a, rk: sample_tokens_jax(a, None, temperature=tv, top_k=kv, top_p=pv, rng_key=rk)) if has_rk else (lambda a: sample_tokens_jax(a, None, temperature=tv, top_k=kv, top_p=pv))
        else:
            body = (lambda a, w, rk: sample_tokens_jax(a, w, temperature=tv, top_k=kv, top_p=pv, rng_key=rk, chunk_rows=cv)) if has_rk else (lambda a, w: sample_tokens_jax(a, w, temperature=tv, top_k=kv, top_p=pv, chunk_rows=cv))
        _COMPILED_CACHE[ck] = sjit(body)
    fn = _COMPILED_CACHE[ck]
    xp = _prep_2d_padded(jax, x, feat, bucket)
    ids_p, nk = (fn(xp, rng_key) if has_rk else fn(xp)) if lm is None else (fn(xp, lm, rng_key) if has_rk else fn(xp, lm))
    return (ids_p if return_bucketed else _slice_rows(jax, ids_p, n_rows)), nk


def spec_verify_accept_jax(
    target_logits_or_ids: Any, draft_ids: Any, *, draft_probs: Any = None, rng_key: Any = None, greedy: bool = True,
) -> Dict[str, Any]:
    """Pure-JAX static-graph speculative verification, rejection sampling, accept counts, and bonus token."""
    import jax, jax.numpy as jnp
    d_ids = jnp.asarray(draft_ids, dtype=jnp.int32)
    batch, k = int(d_ids.shape[0]), int(d_ids.shape[1])
    b_idx, pos_grid = jnp.arange(batch, dtype=jnp.int32), jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    if greedy:
        tgt = jnp.asarray(target_logits_or_ids)
        t_ids = tgt.astype(jnp.int32) if tgt.ndim == 2 else jnp.argmax(tgt, axis=-1).astype(jnp.int32)
        mask = jnp.cumprod((t_ids[:, :k] == d_ids).astype(jnp.int32), axis=-1).astype(jnp.bool_)
        cnt = jnp.sum(mask.astype(jnp.int32), axis=-1)
        bonus, nk = t_ids[b_idx, cnt], rng_key
    else:
        ku, kb, nk = jax.random.split(jax.random.PRNGKey(0) if rng_key is None else rng_key, 3)
        p_tgt = jax.nn.softmax(jnp.asarray(target_logits_or_ids, dtype=jnp.float32), axis=-1)
        p_tok = jnp.take_along_axis(p_tgt[:, :k, :], d_ids[..., None], axis=-1)[..., 0]
        dp = None if draft_probs is None else jnp.asarray(draft_probs, dtype=jnp.float32)
        q_tok = jnp.ones_like(p_tok) if dp is None else (jnp.take_along_axis(dp, d_ids[..., None], axis=-1)[..., 0] if dp.ndim == 3 else dp)
        mask = jnp.cumprod((jax.random.uniform(ku, (batch, k), jnp.float32) <= jnp.minimum(1.0, p_tok / jnp.maximum(q_tok, 1e-12))).astype(jnp.int32), axis=-1).astype(jnp.bool_)
        cnt = jnp.sum(mask.astype(jnp.int32), axis=-1)
        tgt_at = p_tgt[b_idx, cnt]
        if dp is not None and dp.ndim == 3:
            res = jnp.maximum(0.0, tgt_at - dp[b_idx, jnp.minimum(cnt, jnp.int32(max(0, k - 1)))])
            rs = jnp.sum(res, axis=-1, keepdims=True)
            dist = jnp.where((cnt < jnp.int32(k))[:, None], jnp.where(rs > 1e-12, res / jnp.maximum(rs, 1e-12), tgt_at), tgt_at)
        else:
            dist = tgt_at
        bonus = jax.random.categorical(kb, jnp.log(jnp.maximum(dist, jnp.float32(1e-30))), axis=-1).astype(jnp.int32)
    pad_d = jnp.concatenate([d_ids, jnp.full((batch, 1), -1, jnp.int32)], axis=-1)
    return {
        "accepted_mask": mask,
        "accept_counts": cnt,
        "bonus_tokens": bonus,
        "output_tokens": jnp.where(pos_grid < cnt[:, None], pad_d, jnp.where(pos_grid == cnt[:, None], bonus[:, None], jnp.int32(-1))),
        "next_rng_key": nk,
    }


def compiled_spec_verify_accept(
    target_logits_or_ids: Any, draft_ids: Any, *, draft_probs: Any = None, rng_key: Any = None, greedy: bool = True,
) -> Dict[str, Any]:
    """Static-graph compiled speculative verify + accept/reject (pure-NumPy fallback ONLY for host ndarrays)."""
    if not (_is_jax_array(target_logits_or_ids) or _is_jax_array(draft_ids)):
        import numpy as np
        d_ids, tgt = np.asarray(draft_ids, np.int32), np.asarray(target_logits_or_ids)
        t_ids = tgt.astype(np.int32) if tgt.ndim == 2 else np.argmax(tgt, axis=-1).astype(np.int32)
        batch, k = int(d_ids.shape[0]), int(d_ids.shape[1])
        mask = np.cumprod((t_ids[:, :k] == d_ids).astype(np.int32), axis=-1).astype(bool)
        cnt = np.sum(mask.astype(np.int32), axis=-1)
        bonus = t_ids[np.arange(batch), cnt].astype(np.int32)
        pos = np.arange(k + 1, dtype=np.int32)[None, :]
        pad = np.concatenate([d_ids, np.full((batch, 1), -1, np.int32)], axis=-1)
        return {
            "accepted_mask": mask,
            "accept_counts": cnt,
            "bonus_tokens": bonus,
            "output_tokens": np.where(pos < cnt[:, None], pad, np.where(pos == cnt[:, None], bonus[:, None], -1)).astype(np.int32),
            "next_rng_key": rng_key,
        }
    import jax, jax.numpy as jnp
    tgt = jnp.asarray(target_logits_or_ids)
    d_ids = jnp.asarray(draft_ids)
    dp = None if draft_probs is None else jnp.asarray(draft_probs)
    has_dp, has_rk = dp is not None, rng_key is not None
    ck = (
        "spec_verify", tuple(int(s) for s in tgt.shape), tgt.dtype, tuple(int(s) for s in d_ids.shape), d_ids.dtype,
        (None if dp is None else (tuple(int(s) for s in dp.shape), dp.dtype)), bool(greedy), has_rk,
    )
    if ck not in _COMPILED_CACHE:
        sjit = _sampling_step_jit(jax)
        if greedy:
            body: Any = lambda t, d: spec_verify_accept_jax(t, d, greedy=True)
        elif has_dp and has_rk:
            body = lambda t, d, q, rk: spec_verify_accept_jax(t, d, draft_probs=q, rng_key=rk, greedy=False)
        elif has_dp:
            body = lambda t, d, q: spec_verify_accept_jax(t, d, draft_probs=q, greedy=False)
        elif has_rk:
            body = lambda t, d, rk: spec_verify_accept_jax(t, d, rng_key=rk, greedy=False)
        else:
            body = lambda t, d: spec_verify_accept_jax(t, d, greedy=False)
        _COMPILED_CACHE[ck] = sjit(body)
    fn = _COMPILED_CACHE[ck]
    if greedy:
        return {**fn(tgt, d_ids), "next_rng_key": rng_key}
    if has_dp:
        return fn(tgt, d_ids, dp, rng_key) if has_rk else fn(tgt, d_ids, dp)
    return fn(tgt, d_ids, rng_key) if has_rk else fn(tgt, d_ids)


def compiled_lm_head_logits(
    hiddens: Any, lm_head: Any, *, buckets: Sequence[int] = DEFAULT_SAMPLE_BUCKETS,
    out_sharding: Any = None, return_bucketed: bool = False,
) -> Any:
    """Compute float32 ``[N, V]`` logits via static-graph compiled ``lm_head`` dot (NumPy fallback for host arrays)."""
    if not (_is_jax_array(lm_head) or _is_jax_array(hiddens)):
        import numpy as np
        from rtp_llm.tpu.worker.runtime import bf16_wire

        lm = np.asarray(lm_head)
        if lm.ndim != 2:
            raise ValueError(f"lm_head must be 2D [V, H], got {lm.shape}")
        x = np.asarray(hiddens, dtype=np.float32).reshape(-1, int(lm.shape[1]))
        w = bf16_wire.bf16_u16_to_f32(lm) if lm.dtype == np.uint16 else lm.astype(np.float32)
        return (x @ w.T).astype(np.float32)
    import jax, jax.lax as lax, jax.numpy as jnp

    x, lm = jnp.asarray(hiddens), jnp.asarray(lm_head)
    if lm.ndim != 2:
        raise ValueError(f"lm_head must be 2D [V, H], got {lm.shape}")
    vocab, hidden = int(lm.shape[0]), int(lm.shape[1])
    n_rows = 1 if x.ndim == 1 else int(x.size // hidden)
    bucket = _pick_bucket(n_rows, buckets)
    ck = ("lm_head_logits", bucket, vocab, hidden, x.dtype, lm.dtype, _sharding_key(out_sharding))
    if ck not in _COMPILED_CACHE:
        is_u16 = lm.dtype == jnp.uint16
        _COMPILED_CACHE[ck] = _sampling_step_jit(jax, out_sharding=out_sharding)(
            lambda a, w: _lm_logits(a, w, is_u16, jnp, lax)
        )
    xp = _prep_2d_padded(jax, x, hidden, bucket)
    res_b = _COMPILED_CACHE[ck](xp, lm)
    return res_b if return_bucketed else _slice_rows(jax, res_b, n_rows)
