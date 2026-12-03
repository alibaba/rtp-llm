# -*- coding: utf-8 -*-
"""Unified multimodal embedding decoding, scattering, slicing, and MRoPE preparation."""
from __future__ import annotations

import inspect
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rtp_llm.tpu.protocol import (
    INPUT_MM_EXTRA_INPUT, INPUT_MM_FEATURE_LOCS, INPUT_MM_FEATURES,
    INPUT_MROPE_POSITIONS, INPUT_TEXT_TOKENS_MASK, TensorPayload,
)
from rtp_llm.tpu.worker.modules.base.rope import (
    ResolvedRopeParams, apply_partial_rope_jax, mrope_cos_sin_jax, resolve_rope_params,
    rope_cos_sin_jax, rotary_dim_of, yarn_get_mscale,
)

__all__ = [
    "ResolvedRopeParams", "apply_partial_rope_jax", "bucket_decode_rope_positions", "clamp_token_ids_for_embed",
    "compute_spmd_mm_embeds", "decode_mm_extra_input", "decode_mm_features", "decode_rope_differs",
    "embed_and_scatter_mm_spmd", "executor_vl_support", "extract_vl_inputs", "mrope_cos_sin_jax",
    "parse_mrope_positions", "parse_text_tokens_mask", "prefill_cos_sin_device",
    "prepare_prefill_mrope", "rebase_mm_features_for_slices", "resolve_ple_token_ids",
    "resolve_rope_params", "rope_cos_sin_jax", "rotary_dim_of", "scatter_mm_embeddings",
    "scatter_mm_embeddings_jax", "scatter_mm_embeddings_np", "scatter_mm_slices_np",
    "select_vl_kwargs", "slice_multimodal_inputs", "yarn_get_mscale",
]

_SIG_CACHE: Dict[Any, Tuple[bool, bool]] = {}
_EMBED_LOOKUP_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _bf16_wire_mod() -> Any:
    from rtp_llm.tpu.worker.runtime import bf16_wire
    return bf16_wire


def _is_wire_tuple(item: Any) -> bool:
    return type(item) in (tuple, list) and len(item) == 3 and type(item[0]) in (bytes, bytearray, memoryview)


def _decode_any_wire(val: Any) -> Optional[Any]:
    if val is None:
        return None
    import numpy as np
    if type(val) is TensorPayload:
        val = val.to_wire()
    if _is_wire_tuple(val):
        raw_b, dt, shp = val[0], str(val[1]).lower(), tuple(int(x) for x in val[2])
        if dt == "bfloat16":
            return _bf16_wire_mod().bf16_u16_to_f32(np.frombuffer(raw_b, dtype=np.uint16).reshape(shp))
        if dt in ("float16", "float32"):
            return np.frombuffer(raw_b, dtype=np.dtype(dt)).reshape(shp).astype(np.float32, copy=True)
        raise ValueError(f"unsupported multimodal feature dtype {dt!r}")
    return np.asarray(val, dtype=np.float32)


def _decode_wire_feature(item: Any) -> Any:
    if (arr := _decode_any_wire(item)) is None:
        raise ValueError("multimodal feature item must not be None")
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"multimodal feature must be 2-D [L, H], got {arr.shape}")
    return arr


def decode_mm_features(inputs: Mapping[str, Any]) -> Tuple[List[Any], List[int]]:
    """Extract ``(features, locs)`` from worker protocol inputs; empty if absent."""
    if INPUT_MM_FEATURES not in inputs or not (raw_feats := inputs[INPUT_MM_FEATURES]):
        return [], []
    raw_locs = inputs[INPUT_MM_FEATURE_LOCS] if INPUT_MM_FEATURE_LOCS in inputs else None
    locs = [] if raw_locs is None else [int(x) for x in raw_locs]
    if len(locs) != len(raw_feats):
        raise ValueError(f"mm_feature_locs length {len(locs)} != mm_features count {len(raw_feats)}")
    return [_decode_wire_feature(item) for item in raw_feats], locs


def decode_mm_extra_input(inputs: Mapping[str, Any]) -> Optional[List[List[int]]]:
    """Extract per-feature multimodal extra token IDs from worker protocol inputs."""
    raw = inputs[INPUT_MM_EXTRA_INPUT] if INPUT_MM_EXTRA_INPUT in inputs else None
    if not raw:
        return None
    import numpy as np
    out: List[List[int]] = []
    for item in raw:
        if item is None:
            out.append([])
        else:
            arr = np.asarray(item, dtype=np.int32).reshape(-1)
            out.append([int(v) for v in arr.tolist()])
    return out if any(out) else None


def parse_text_tokens_mask(inputs: Mapping[str, Any], total_tokens: Optional[int] = None) -> Optional[List[int]]:
    """Parse ``text_tokens_mask`` into a validated ``list[int]`` (or ``None`` if absent/empty)."""
    raw = inputs[INPUT_TEXT_TOKENS_MASK] if INPUT_TEXT_TOKENS_MASK in inputs else None
    if raw is None:
        return None
    import numpy as np
    arr = np.asarray(raw, dtype=np.int32).reshape(-1)
    if arr.size == 0:
        return None
    if total_tokens is not None and arr.size != int(total_tokens):
        raise ValueError(f"text_tokens_mask length {arr.size} != total_tokens={int(total_tokens)}")
    return [int(v) for v in arr.tolist()]


def resolve_ple_token_ids(
    token_ids: Sequence[int], eos_token_id: int, *,
    text_tokens_mask: Optional[Sequence[int]] = None,
    mm_extra_input: Optional[Sequence[Sequence[int]]] = None,
    mm_feature_locs: Optional[Sequence[int]] = None,
) -> Any:
    """Resolve per-token IDs for PLE n-gram hashing/lookup across multimodal inputs."""
    import numpy as np
    eos = int(eos_token_id)
    raw_i64 = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    n_tok = int(raw_i64.shape[0])
    if n_tok == 0:
        return np.zeros((0,), dtype=np.int32)
    if text_tokens_mask is not None and len(text_tokens_mask) == n_tok:
        mask = np.asarray(text_tokens_mask, dtype=np.int32).reshape(-1)
        raw_i64 = np.where(mask == 0, np.int64(eos), raw_i64)
    i32_info = np.iinfo(np.int32)
    out = np.where((raw_i64 >= i32_info.min) & (raw_i64 <= i32_info.max), raw_i64, np.int64(eos)).astype(np.int32)
    if mm_extra_input and mm_feature_locs is not None and len(mm_extra_input) == len(mm_feature_locs):
        for ex_ids, loc in zip(mm_extra_input, mm_feature_locs):
            if not ex_ids:
                continue
            start = int(loc)
            ex_arr = np.asarray(ex_ids, dtype=np.int32).reshape(-1)
            ov_s, ov_e = max(0, start), min(n_tok, start + int(ex_arr.shape[0]))
            if ov_e > ov_s:
                out[ov_s:ov_e] = ex_arr[ov_s - start : ov_e - start]
    return out


def clamp_token_ids_for_embed(token_ids: Any, text_tokens_mask: Optional[Any], vocab_size: int) -> Any:
    """Zero-fill non-text token positions and safely clamp token IDs to ``[0, vocab_size)``."""
    import numpy as np
    arr, v = np.asarray(token_ids, dtype=np.int32).copy(), max(int(vocab_size), 1)
    if text_tokens_mask is not None:
        mask, flat = np.asarray(text_tokens_mask, dtype=np.int32).reshape(-1), arr.reshape(-1)
        if mask.size > flat.size:
            mask = mask[: flat.size]
        elif mask.size < flat.size:
            raise ValueError(f"text_tokens_mask length {mask.size} != token_ids length {flat.size}")
        arr = np.where(mask.reshape(arr.shape) == 0, np.int32(0), arr)
    return np.clip(arr, 0, v - 1).astype(np.int32, copy=False)


def _norm_mrope(raw: Any, total_tokens: Optional[int] = None) -> Optional[Any]:
    if raw is None:
        return None
    import numpy as np
    arr = np.asarray(raw, dtype=np.int32)
    if arr.size == 0:
        return None
    if total_tokens is not None:
        t_len = int(total_tokens)
        if arr.shape == (3, t_len):
            return np.ascontiguousarray(arr)
        if arr.shape == (t_len, 3):
            return np.ascontiguousarray(arr.T)
        if arr.ndim == 1 and arr.size == 3 * t_len:
            return np.ascontiguousarray(arr.reshape(t_len, 3).T)
        raise ValueError(f"mrope_positions shape {arr.shape} incompatible with total_tokens={t_len}")
    if arr.ndim == 2 and arr.shape[0] == 3:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr.T
    return arr.reshape(arr.size // 3, 3).T if (arr.ndim == 1 and arr.size % 3 == 0) else None


def parse_mrope_positions(inputs: Mapping[str, Any], total_tokens: int) -> Optional[Any]:
    """Normalize ``mrope_positions`` into contiguous ``(3, total_tokens)`` int32 array."""
    raw_mrope = inputs[INPUT_MROPE_POSITIONS] if INPUT_MROPE_POSITIONS in inputs else None
    return _norm_mrope(raw_mrope, int(total_tokens))


def _validate_scatter_args(total_tokens: int, hidden_size: int, feats: Sequence[Any], mm_locs: Sequence[int]) -> None:
    if len(feats) != len(mm_locs):
        raise ValueError(f"mm_features count {len(feats)} != mm_locs count {len(mm_locs)}")
    for idx, (feat, loc) in enumerate(zip(feats, mm_locs)):
        shp = feat.shape
        if len(shp) != 2 or int(shp[1]) != hidden_size:
            raise ValueError(f"mm_feature[{idx}] shape {shp} incompatible with hidden_size={hidden_size}")
        f_len, start = int(shp[0]), int(loc)
        if f_len > 0 and (start < 0 or start + f_len > total_tokens):
            raise ValueError(f"mm_feature[{idx}] range [{start}, {start + f_len}) out of bounds [0, {total_tokens})")


def rebase_mm_features_for_slices(
    mm_features: Sequence[Any],
    mm_feature_locs: Optional[Sequence[int]],
    slices: Sequence[Tuple[int, int]],
) -> Tuple[List[Any], List[int]]:
    """Slice and rebase ``(mm_features, mm_feature_locs)`` onto concatenated source ranges ``slices``."""
    if not mm_features:
        return [], []
    locs = mm_feature_locs or ()
    out_feats: List[Any] = []
    out_locs: List[int] = []
    cur_base = 0
    for lo, hi in slices:
        lo_i, hi_i = int(lo), int(hi)
        for feat, loc in zip(mm_features, locs):
            loc_i = int(loc)
            f_len = int(len(feat))
            ov_s, ov_e = max(lo_i, loc_i), min(hi_i, loc_i + f_len)
            if ov_e > ov_s:
                out_feats.append(feat[ov_s - loc_i : ov_e - loc_i])
                out_locs.append(cur_base + (ov_s - lo_i))
        cur_base += max(0, hi_i - lo_i)
    return out_feats, out_locs


def scatter_mm_slices_np(
    mm_features: Sequence[Any],
    mm_feature_locs: Optional[Sequence[int]],
    token_shape: Tuple[int, ...],
    hidden_size: int,
    placements: Sequence[Tuple[int, int, Tuple[int, ...]]],
    *,
    dtype: Any = None,
) -> Tuple[Any, Any]:
    """Allocate ``(*token_shape, hidden_size)`` + bool mask and scatter overlapping MM slices.

    Each placement is ``(src_lo, src_hi, dst_coord)`` where ``dst_coord = (*prefix_indices, tok_offset)``
    specifies the destination slice along the last axis of ``token_shape``.
    """
    import numpy as np
    out_dt = np.float32 if dtype is None else dtype
    t_shape = tuple(int(d) for d in token_shape)
    mm_emb = np.zeros((*t_shape, int(hidden_size)), dtype=out_dt)
    mm_mask = np.zeros(t_shape, dtype=bool)
    if not mm_features:
        return mm_emb, mm_mask
    locs = mm_feature_locs or ()
    for feat, loc in zip(mm_features, locs):
        loc_i = int(loc)
        f_arr = np.asarray(_decode_wire_feature(feat), dtype=out_dt) if (type(feat) is TensorPayload or _is_wire_tuple(feat)) else np.asarray(feat, dtype=out_dt)
        f_len = int(f_arr.shape[0])
        if f_len <= 0:
            continue
        for src_lo, src_hi, dst_coord in placements:
            lo_i, hi_i = int(src_lo), int(src_hi)
            ov_s, ov_e = max(lo_i, loc_i), min(hi_i, loc_i + f_len)
            if ov_e <= ov_s:
                continue
            dst_base = int(dst_coord[-1])
            dst_idx = (*tuple(int(i) for i in dst_coord[:-1]), slice(dst_base + (ov_s - lo_i), dst_base + (ov_e - lo_i)))
            mm_emb[dst_idx] = f_arr[ov_s - loc_i : ov_e - loc_i]
            mm_mask[dst_idx] = True
    return mm_emb, mm_mask


def scatter_mm_embeddings_jax(embed_rows: Any, mm_features: Sequence[Any], mm_locs: Sequence[int], jnp: Any = None) -> Any:
    """Scatter multimodal embeddings ``[L_i, H]`` into JAX ``embed_rows [T, H]``."""
    if not mm_features:
        return embed_rows
    if jnp is None:
        import jax.numpy as jnp
    out = jnp.asarray(embed_rows)
    feats = [jnp.asarray(f, dtype=out.dtype) for f in mm_features]
    _validate_scatter_args(int(out.shape[0]), int(out.shape[1]), feats, mm_locs)
    for arr, loc in zip(feats, mm_locs):
        if (f_len := int(arr.shape[0])) > 0:
            out = out.at[int(loc) : int(loc) + f_len].set(arr)
    return out


def scatter_mm_embeddings_np(embed_rows: Any, mm_features: Sequence[Any], mm_locs: Sequence[int]) -> Any:
    """Scatter multimodal embeddings ``[L_i, H]`` into NumPy ``embed_rows [T, H]``."""
    import numpy as np
    out = np.array(embed_rows, copy=True)
    if not mm_features:
        return out
    if len(mm_features) != len(mm_locs):
        raise ValueError(f"mm_features count {len(mm_features)} != mm_locs count {len(mm_locs)}")
    feats = [np.asarray(_decode_wire_feature(f), dtype=out.dtype) for f in mm_features]
    _validate_scatter_args(int(out.shape[0]), int(out.shape[1]), feats, mm_locs)
    for arr, loc in zip(feats, mm_locs):
        if (f_len := int(arr.shape[0])) > 0:
            out[int(loc) : int(loc) + f_len] = arr
    return out


def scatter_mm_embeddings(xp: Any, embed_rows: Any, mm_features: Sequence[Any], mm_locs: Sequence[int]) -> Any:
    """Scatter ``mm_features`` into ``embed_rows`` for either NumPy or JAX."""
    if not mm_features:
        return embed_rows
    import numpy as np
    if xp is not np:
        return scatter_mm_embeddings_jax(embed_rows, mm_features, mm_locs, xp)
    return scatter_mm_embeddings_np(embed_rows, mm_features, mm_locs)


def slice_multimodal_inputs(inputs: Mapping[str, Any], start: int, end: int, *, total_tokens: Optional[int] = None) -> Dict[str, Any]:
    """Slice and rebase multimodal keys cleanly for token sub-range ``[start, end)``."""
    import numpy as np
    s, e, out = int(start), int(end), {}
    raw_mrope = inputs[INPUT_MROPE_POSITIONS] if INPUT_MROPE_POSITIONS in inputs else None
    if (arr := _norm_mrope(raw_mrope, None if total_tokens is None else int(total_tokens))) is not None:
        out[INPUT_MROPE_POSITIONS] = [row[s:e].tolist() for row in arr]
    raw_feats = inputs[INPUT_MM_FEATURES] if INPUT_MM_FEATURES in inputs else None
    raw_locs = inputs[INPUT_MM_FEATURE_LOCS] if INPUT_MM_FEATURE_LOCS in inputs else None
    raw_extra = inputs[INPUT_MM_EXTRA_INPUT] if INPUT_MM_EXTRA_INPUT in inputs else None
    has_extra = bool(raw_extra)
    if raw_feats and raw_locs is not None:
        kept_feats, kept_locs, kept_extra, bf16_mod = [], [], [], None
        for idx, (feat, loc) in enumerate(zip(raw_feats, raw_locs)):
            f_arr = _decode_wire_feature(feat)
            ov_s, ov_e = max(s, int(loc)), min(e, int(loc) + int(f_arr.shape[0]))
            if ov_e <= ov_s:
                continue
            rel_s, rel_e = ov_s - int(loc), ov_e - int(loc)
            sub = f_arr[rel_s:rel_e]
            if _is_wire_tuple(feat) and str(feat[1]).lower() == "float32":
                kept_feats.append((np.ascontiguousarray(sub, dtype=np.float32).tobytes(), "float32", [int(sub.shape[0]), int(sub.shape[1])]))
            elif _is_wire_tuple(feat):
                bf16_mod = bf16_mod or _bf16_wire_mod()
                kept_feats.append(bf16_mod.encode_bf16_wire(sub))
            else:
                kept_feats.append(sub)
            kept_locs.append(ov_s - s)
            if has_extra and idx < len(raw_extra) and raw_extra[idx] is not None:
                ex_arr = np.asarray(raw_extra[idx], dtype=np.int32).reshape(-1)
                kept_extra.append([int(v) for v in ex_arr[rel_s:rel_e].tolist()])
        if kept_feats:
            out[INPUT_MM_FEATURES], out[INPUT_MM_FEATURE_LOCS] = kept_feats, kept_locs
            if kept_extra and len(kept_extra) == len(kept_feats):
                out[INPUT_MM_EXTRA_INPUT] = kept_extra
    if INPUT_TEXT_TOKENS_MASK in inputs and (raw_mask := inputs[INPUT_TEXT_TOKENS_MASK]) is not None:
        out[INPUT_TEXT_TOKENS_MASK] = [int(v) for v in raw_mask[s:e]]
    return out


def prefill_cos_sin_device(
    n_full: int, has_mrope: bool, mrope_pos: Any, pos_l: Any, ci: Any, t_loc: int, cp_s: int,
    cfg: Any, rp: Union[ResolvedRopeParams, Mapping[str, Any]], attn_faces: Any, jnp: Any, lax: Any,
) -> Optional[Tuple[Any, Any]]:
    """Compute prefill RoPE/MRoPE ``(cos, sin)`` on device (CP-sharded when ``cp_s > 1``)."""
    if n_full <= 0:
        return None
    if type(rp) is ResolvedRopeParams:
        partial_rotary, rope_theta, mrope_sec = rp.partial_rotary_factor, rp.rope_theta, rp.mrope_section
    else:
        partial_rotary, rope_theta, mrope_sec = rp["partial_rotary_factor"], rp["rope_theta"], rp["mrope_section"]
    if has_mrope and mrope_pos is not None:
        mrope_l = lax.dynamic_slice(mrope_pos, (0, ci * t_loc), (3, t_loc)) if cp_s > 1 else mrope_pos
        return attn_faces.mrope_cos_sin_device(mrope_l, cfg.head_dim, partial_rotary, rope_theta, mrope_sec, jnp)
    return attn_faces.rope_cos_sin_device(pos_l, cfg.head_dim, partial_rotary, rope_theta, jnp)


def prepare_prefill_mrope(
    mrope_positions: Optional[Any], ref_positions: Any, t_real: int, tb: int, has_full_layers: bool,
) -> Tuple[bool, Optional[Any]]:
    """Detect whether 3D MRoPE diverges from 1D ``ref_positions`` and pad to bucket width ``tb``."""
    if mrope_positions is None or not has_full_layers:
        return False, None
    import numpy as np
    m_arr = np.asarray(mrope_positions, dtype=np.int32)
    if m_arr.shape != (3, t_real):
        return False, None
    ref = np.asarray(ref_positions, dtype=np.int32)[:t_real]
    if np.array_equal(m_arr[0], ref) and np.array_equal(m_arr[1], ref) and np.array_equal(m_arr[2], ref):
        return False, None
    mrope_pad = np.zeros((3, tb), dtype=np.int32)
    mrope_pad[:, :t_real] = m_arr
    return True, mrope_pad


def decode_rope_differs(mrope_positions: Optional[Any], seq_lens: Sequence[int], has_full_layers: bool = True) -> bool:
    if mrope_positions is None or not has_full_layers:
        return False
    import numpy as np
    m_arr = np.asarray(mrope_positions, dtype=np.int32)
    if m_arr.ndim != 2 or m_arr.shape[0] < 1 or m_arr.shape[1] != len(seq_lens):
        return False
    return bool(np.any(m_arr != np.asarray(seq_lens, dtype=np.int32)[None, :]))


def bucket_decode_rope_positions(
    packed_seq_lens: Any, mrope_positions: Optional[Any], orig_to_slot: Sequence[int], rope_differs: bool,
) -> Any:
    import numpy as np
    rope_pos_bucket = np.asarray(packed_seq_lens, dtype=np.int32).copy()
    if rope_differs and mrope_positions is not None:
        m_arr = np.asarray(mrope_positions, dtype=np.int32)
        for orig_i, slot_i in enumerate(orig_to_slot):
            rope_pos_bucket[int(slot_i)] = int(m_arr[0, orig_i])
    return rope_pos_bucket


def embed_and_scatter_mm_spmd(
    token_ids: Sequence[int], vocab_size: int, weights_tree: Optional[Mapping[str, Any]], mm_features: Sequence[Any],
    mm_feature_locs: Optional[Sequence[int]], rep_sharding: Any,
) -> Any:
    """Multi-host safe SPMD token embedding lookup + multimodal scatter."""
    emb_w = weights_tree["embed"] if weights_tree is not None and "embed" in weights_tree else None
    if emb_w is None:
        return None
    import jax, jax.numpy as jnp, numpy as np
    from rtp_llm.tpu.worker.runtime import spmd_mesh
    tok_np = np.clip(np.asarray(token_ids, dtype=np.int32), 0, max(int(vocab_size), 1) - 1)
    tok_dev = spmd_mesh.put_host_array_to_global_sharding(jax, tok_np, tok_np.shape, rep_sharding)
    h_base = jnp.asarray(emb_w, jnp.float32)[tok_dev]
    feats_dev = [
        spmd_mesh.put_host_array_to_global_sharding(jax, f_np, f_np.shape, rep_sharding)
        for f_np in (np.asarray(f, dtype=np.float32) for f in mm_features)
    ]
    return scatter_mm_embeddings_jax(h_base, feats_dev, mm_feature_locs or (), jnp)


def compute_spmd_mm_embeds(
    plan: Any, token_ids: Any, mm_features: Sequence[Any], mm_locs: Sequence[int], text_tokens_mask: Optional[Any] = None,
) -> Any:
    """Compute ``[T, H]`` float32 pre-scattered multimodal embeddings using ``plan.sharded_embed_prefill``."""
    import numpy as np
    emb = plan.sharded_embed_prefill
    if emb is None:
        raise ValueError("plan.sharded_embed_prefill is required to compute multimodal embeddings")
    safe_ids = clamp_token_ids_for_embed(token_ids, text_tokens_mask, int(emb.shape[0])).reshape(-1)
    if type(emb) is np.ndarray:
        rows_np = np.asarray(emb[safe_ids], dtype=np.float32)
    else:
        import jax, jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P
        from rtp_llm.tpu.worker.runtime import spmd_mesh
        mesh = plan.prefill_mesh
        emb_sh = emb.sharding
        rep_sh = NamedSharding(mesh, P()) if mesh is not None else emb_sh
        ck = (id(mesh), emb_sh, tuple(emb.shape), str(emb.dtype))
        if ck in _EMBED_LOOKUP_CACHE:
            fn = _EMBED_LOOKUP_CACHE[ck]
        else:
            _lk = lambda e, idx: e[idx].astype(jnp.float32)
            fn = _EMBED_LOOKUP_CACHE.setdefault(ck, jax.jit(_lk, out_shardings=rep_sh) if rep_sh is not None else jax.jit(_lk))
        if rep_sh is not None:
            ids_np = np.ascontiguousarray(safe_ids, dtype=np.int32)
            ids_dev = spmd_mesh.put_host_array_to_global_sharding(jax, ids_np, ids_np.shape, rep_sh)
            rows_np = spmd_mesh.to_host_np(jax, fn(emb, ids_dev), dtype=np.float32)
        else:
            rows_np = np.asarray(jax.device_get(fn(emb, jnp.asarray(safe_ids, dtype=jnp.int32))), dtype=np.float32)
    return scatter_mm_embeddings_np(rows_np, mm_features, mm_locs).astype(np.float32, copy=False)


def extract_vl_inputs(inputs: Mapping[str, Any], total_tokens: int) -> Tuple[List[Any], List[int], Optional[Any]]:
    return *decode_mm_features(inputs), parse_mrope_positions(inputs, total_tokens)


def executor_vl_support(fn: Any) -> Tuple[bool, bool]:
    key = fn.__func__ if inspect.ismethod(fn) else fn
    if key in _SIG_CACHE and _SIG_CACHE[key] is not None:
        return _SIG_CACHE[key]
    try:
        params = inspect.signature(fn).parameters
        has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        res = (has_kw or ("mm_features" in params and "mm_feature_locs" in params), has_kw or "mrope_positions" in params)
    except (TypeError, ValueError):
        res = (False, False)
    _SIG_CACHE[key] = res
    return res


def select_vl_kwargs(
    fn: Any, *, mm_features: Optional[Sequence[Any]], mm_feature_locs: Optional[Sequence[int]],
    mrope_positions: Optional[Any], all_decode: bool, seq_lens: Sequence[int], hidden_in: Any = None, exec_name: str = "executor",
) -> Dict[str, Any]:
    supports_mm, supports_mrope = executor_vl_support(fn)
    out: Dict[str, Any] = {}
    if bool(mm_features) and hidden_in is None:
        if not supports_mm:
            raise NotImplementedError(f"{exec_name} does not accept mm_features/mm_feature_locs")
        out["mm_features"], out["mm_feature_locs"] = mm_features, mm_feature_locs or []
    if mrope_positions is not None:
        if supports_mrope:
            out["mrope_positions"] = mrope_positions
        else:
            import numpy as np
            needs_mrope = (
                decode_rope_differs(mrope_positions, seq_lens, True) if all_decode
                else not (mrope_positions.shape[0] == 3 and np.all(mrope_positions[1:] == mrope_positions[:1]))
            )
            if needs_mrope:
                raise NotImplementedError(f"{exec_name} does not accept mrope_positions")
    return out
