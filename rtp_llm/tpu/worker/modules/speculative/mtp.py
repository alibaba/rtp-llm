# -*- coding: utf-8 -*-
"""Unified pure-JAX MTP speculative decoding contracts, wire helpers, and draft primitives."""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_MM_FEATURE_LOCS, INPUT_MM_FEATURES,
    MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_SEED_HIDDENS, MTP_INPUT_SEED_TOKENS,
    TensorPayload, WorkerRequestError,
)

__all__ = [
    "ASSUMED_ACCEPT_RATE", "DEFER_ROUND_IDS_ATTR", "MTP_NUM_BLOCKS_KEY", "SKIP_ROUND_LAST_HIDDEN_ATTR",
    "SKIP_WIRE_HIDDENS_ATTR", "DevicePairedHiddens", "DraftKVState", "MtpCommitResult", "MtpDraftRunnerBase",
    "MtpProposalResult", "MtpRoundResult", "MtpRunnerMixin", "align_array_to_ref", "build_commit_batch_meta",
    "compiled_mtp_commit_and_propose", "compiled_mtp_propose_steps", "draft_kv_len",
    "flatten_paired_hiddens", "merge_aux_hidden_wire", "mtp_commit_and_propose_from_payload",
    "mtp_commit_dispatch", "mtp_commit_from_payload", "mtp_concat_rows", "mtp_fuse_hidden_embed",
    "mtp_greedy_sample_chunked", "mtp_hidden_from_wire", "mtp_hidden_to_wire", "mtp_propose_from_payload",
    "mtp_propose_loop", "pack_block_tables_np", "parse_draft_pool_config", "reset_mtp_compile_cache",
    "split_rows_compiled", "validate_hidden_wire_width", "validate_mtp_wire_keys",
]

_MTP_GRAPH_CACHE: Dict[Any, Any] = {}


def reset_mtp_compile_cache() -> None:
    _MTP_GRAPH_CACHE.clear()

ASSUMED_ACCEPT_RATE = 0.7
MTP_NUM_BLOCKS_KEY, SKIP_WIRE_HIDDENS_ATTR = "mtp_num_blocks", "skip_wire_hiddens"
DEFER_ROUND_IDS_ATTR, SKIP_ROUND_LAST_HIDDEN_ATTR = "defer_round_ids", "skip_round_last_hidden"
_PROPOSE_KEYS = (MTP_INPUT_SEED_TOKENS, MTP_INPUT_SEED_HIDDENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_NUM_TOKENS)
_COMMIT_KEYS = (MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS)
_ROUND_KEYS = _COMMIT_KEYS + (MTP_INPUT_NUM_TOKENS,)
_MTP_OFF = "{what} requires MTP draft pool: config['mtp_num_blocks'] is absent (set mtp_num_blocks >= 1)"


def _tensor_shape(x: Any) -> Tuple[int, ...]:
    if x is None:
        return ()
    return tuple(int(d) for d in (x.shape or ()))


def _is_jax_array(x: Any) -> bool:
    mod = type(x).__module__
    return mod.startswith("jax") or mod.startswith("jaxlib")


def _stack_arrs(arrs: Sequence[Any], is_jax: bool, axis: int = 0) -> Any:
    if is_jax:
        import jax.numpy as jnp
        return jnp.stack(arrs, axis=axis)
    import numpy as np
    return np.stack([np.asarray(a) for a in arrs], axis=axis)


@dataclass(frozen=True)
class MtpProposalResult:
    """Canonical MTP propose step output."""
    draft_tokens: Any
    step_hiddens: Any
    kv_lens_after: List[int]
    step_logits: Optional[Any] = None


@dataclass(frozen=True)
class MtpCommitResult:
    """Canonical MTP commit step output."""
    hiddens: Any
    first_proposal: List[int]
    last_hidden: Any
    multi_hiddens: Any = None
    hidden_lens: Optional[List[int]] = None


@dataclass(frozen=True)
class MtpRoundResult:
    """Canonical fused commit(N) + propose(N+1) round output."""
    hiddens: Any
    first_proposal: List[int]
    last_hidden: Any
    draft_tokens: Any
    step_hiddens: Any
    kv_lens_after: List[int]
    draft_ids_device: Any = None
    multi_hiddens: Any = None
    hidden_lens: Optional[List[int]] = None


@dataclass(frozen=True)
class DraftKVState:
    """Draft-side KV pool state passed into MTP propose."""
    block_tables: List[List[int]]
    draft_kv_lens: List[int]
    seed_hiddens: Any = None
    num_pages: Optional[int] = None


@dataclass
class DevicePairedHiddens:
    """Device-resident paired hidden-state carrier avoiding D2H round-trips."""
    tensor: Any
    rows: Optional[Sequence[int]] = None

    def __post_init__(self) -> None:
        shape = _tensor_shape(self.tensor)
        if len(shape) != 2:
            raise ValueError(f"DevicePairedHiddens.tensor must be 2D [total, H], got shape={shape}")
        if self.rows is not None:
            rows = [int(r) for r in self.rows]
            if any(not 0 <= r < shape[0] for r in rows):
                raise ValueError(f"paired rows out of bounds [0, {shape[0]}): {rows}")
            self.rows = rows


def draft_kv_len(target_seq_len: int) -> int:
    """Draft KV length at round boundary = target_seq_len - 1 (shifted stream)."""
    return int(target_seq_len) - 1


def validate_mtp_wire_keys(inputs: Mapping[str, Any], required_keys: Sequence[str], what: str) -> None:
    """Fail-fast if any required MTP protocol key is missing or None."""
    if missing := [k for k in required_keys if k not in inputs or inputs[k] is None]:
        raise ValueError(f"{what} missing required keys {missing}")


def validate_hidden_wire_width(payload: Any, expected_width: int, key: str, what: str) -> None:
    """Validate that a wire tensor 3-tuple has trailing dimension ``expected_width``."""
    shape = list(payload[2]) if type(payload) in (tuple, list) and len(payload) == 3 else None
    if not shape or int(shape[-1]) != int(expected_width):
        raise ValueError(f"{what} ({key}) shape {shape} trailing dim != expected {expected_width}")


def mtp_hidden_from_wire(data: bytes, shape: Sequence[int]) -> Any:
    """Decode raw bf16 wire bytes into a contiguous float32 array of ``shape``."""
    from rtp_llm.tpu.worker.runtime import bf16_wire
    return bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(bytes(data), shape)).copy()


def mtp_hidden_to_wire(tensor: Any) -> Tuple[bytes, str, List[int]]:
    """Encode a JAX or host hidden tensor to ``(bytes, 'bfloat16', shape)``."""
    from rtp_llm.tpu.worker.runtime import bf16_wire
    return bf16_wire.jax_to_wire(tensor) if _is_jax_array(tensor) else bf16_wire.encode_bf16_wire(tensor)


def mtp_concat_rows(rows: Sequence[Any]) -> Any:
    """Concatenate per-sequence hidden row blocks along axis 0 (JAX or host)."""
    if not rows:
        raise ValueError("mtp_concat_rows requires non-empty sequence")
    if _is_jax_array(rows[0]):
        import jax.numpy as jnp
        return jnp.concatenate([jnp.asarray(r).reshape(-1, int(r.shape[-1])) for r in rows], axis=0)
    import numpy as np
    return np.concatenate([np.asarray(r).reshape(-1, np.asarray(r).shape[-1]) for r in rows], axis=0)


def parse_draft_pool_config(cfg_map: Optional[Mapping[str, Any]], key: str = MTP_NUM_BLOCKS_KEY) -> Optional[int]:
    """Parse optional positive integer draft KV pool block count (absent/None/0 -> None)."""
    raw = cfg_map[key] if cfg_map and key in cfg_map else None
    if raw is None or raw is False or raw == 0:
        return None
    if type(raw) is not int or raw < 1:
        raise ValueError(f"{key} must be positive int, got {raw!r}")
    return int(raw)


def merge_aux_hidden_wire(prior_aux: Any, stage_aux: Any) -> Optional[Tuple[bytes, str, List[int]]]:
    """Concatenate PP-stage ``aux_hidden_states`` wire payloads along the feature axis."""
    if prior_aux is None or stage_aux is None:
        return stage_aux if prior_aux is None else prior_aux
    import numpy as np
    (raw_a, dt_a, shp_a), (raw_b, dt_b, shp_b) = prior_aux, stage_aux
    if str(dt_a) != str(dt_b):
        raise ValueError(f"aux_hidden_states dtype mismatch: {dt_a!r} vs {dt_b!r}")
    np_dt = np.uint16 if str(dt_a) == "bfloat16" else np.float32
    a = np.frombuffer(bytes(raw_a), dtype=np_dt).reshape(tuple(int(d) for d in shp_a))
    b = np.frombuffer(bytes(raw_b), dtype=np_dt).reshape(tuple(int(d) for d in shp_b))
    if a.shape[:-1] != b.shape[:-1]:
        raise ValueError(f"aux_hidden_states leading shape mismatch: {a.shape} vs {b.shape}")
    merged = np.ascontiguousarray(np.concatenate([a, b], axis=-1))
    return merged.tobytes(), str(dt_a), [int(d) for d in merged.shape]


def flatten_paired_hiddens(paired_hiddens: Any) -> Any:
    """Normalize DevicePairedHiddens / list-of-rows / 2D array to flat ``[N, H]``."""
    if type(paired_hiddens) is DevicePairedHiddens:
        t = paired_hiddens.tensor
        if paired_hiddens.rows is not None:
            if _is_jax_array(t):
                import jax.numpy as jnp
                t = t[jnp.asarray(list(paired_hiddens.rows), dtype=jnp.int32)]
            else:
                import numpy as np
                t = np.asarray(t)[np.asarray(list(paired_hiddens.rows), dtype=np.int64)]
        return t.reshape(-1, int(t.shape[-1]))
    return mtp_concat_rows(paired_hiddens) if type(paired_hiddens) in (list, tuple) else paired_hiddens.reshape(-1, int(paired_hiddens.shape[-1]))


def _proposer_bool(obj: Any, flag: str) -> bool:
    if MtpDraftRunnerBase not in type(obj).__mro__:
        return False
    if flag == SKIP_WIRE_HIDDENS_ATTR:
        val = obj.skip_wire_hiddens
    elif flag == DEFER_ROUND_IDS_ATTR:
        val = obj.defer_round_ids
    elif flag == SKIP_ROUND_LAST_HIDDEN_ATTR:
        val = obj.skip_round_last_hidden
    else:
        return False
    if type(val) is not bool:
        raise ValueError(f"{flag} must be bool, got {val!r}")
    return val


def _zero_wire(shape: Sequence[int]) -> Tuple[bytes, str, List[int]]:
    dims = [int(d) for d in shape]
    return bytes(math.prod(dims) * 2), "bfloat16", dims


def _ids_to_rows(ids: Any) -> List[List[int]]:
    if _is_jax_array(ids):
        import jax
        rows = jax.device_get(ids).tolist()
    elif type(ids) in (list, tuple):
        rows = [list(r) for r in ids]
    else:
        rows = ids.tolist()
    return [[int(t) for t in row] for row in rows]


def _decode_paired(inputs: Mapping[str, Any], from_wire: Callable[[bytes, List[int]], Any]) -> Any:
    raw = inputs[MTP_INPUT_PAIRED_HIDDENS]
    if type(raw) is DevicePairedHiddens:
        return raw
    w = TensorPayload.from_wire(raw)
    w.validate()
    return from_wire(w.data, list(w.shape))


def _encode_rows(h: Any, cat: Callable[[Sequence[Any]], Any], to_wire: Callable[[Any], Tuple[bytes, str, List[int]]]) -> Tuple[bytes, str, List[int]]:
    return to_wire(cat(h) if type(h) in (list, tuple) else h)


def _unpack_commit_inputs(inputs: Mapping[str, Any], from_wire: Callable[[bytes, List[int]], Any]) -> Tuple[List[List[int]], Any, List[List[int]], List[int]]:
    return (
        [[int(t) for t in r] for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]],
        _decode_paired(inputs, from_wire),
        [[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]],
        [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]],
    )


def mtp_propose_from_payload(
    proposer: Any, inputs: Mapping[str, Any],
    hidden_from_wire: Callable[[bytes, List[int]], Any] = mtp_hidden_from_wire,
    hidden_to_wire: Callable[[Any], Tuple[bytes, str, List[int]]] = mtp_hidden_to_wire,
) -> Dict[str, Any]:
    """Decode wire payload, execute ``proposer.propose``, and re-encode outputs."""
    if proposer is None:
        raise NotImplementedError(_MTP_OFF.format(what="mtp_propose"))
    validate_mtp_wire_keys(inputs, _PROPOSE_KEYS, "mtp_propose")
    w = TensorPayload.from_wire(inputs[MTP_INPUT_SEED_HIDDENS])
    w.validate()
    pool = proposer.pool
    num_pages = None if pool is None else int(pool.num_pages)
    kv = DraftKVState([[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]], [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]], hidden_from_wire(w.data, list(w.shape)), num_pages)
    prop = proposer.propose([int(t) for t in inputs[MTP_INPUT_SEED_TOKENS]], kv, int(inputs[MTP_INPUT_NUM_TOKENS]))
    dh = _zero_wire(_tensor_shape(prop.step_hiddens)) if _proposer_bool(proposer, SKIP_WIRE_HIDDENS_ATTR) else hidden_to_wire(prop.step_hiddens)
    return {"draft_tokens": _ids_to_rows(prop.draft_tokens), "draft_hiddens": dh, "kv_lens_after": [int(v) for v in prop.kv_lens_after]}


def _extract_commit_mm_kwargs(inputs: Mapping[str, Any]) -> Dict[str, Any]:
    if INPUT_MM_FEATURES not in inputs or not inputs[INPUT_MM_FEATURES]:
        if INPUT_MM_FEATURE_LOCS in inputs and inputs[INPUT_MM_FEATURE_LOCS]:
            raise ValueError("mm_feature_locs provided without mm_features")
        return {}
    from rtp_llm.tpu.worker.modules.base.multimodal import decode_mm_features
    mm_feats, mm_locs = decode_mm_features(inputs)
    if not mm_feats:
        return {}
    return {"mm_features": mm_feats, "mm_feature_locs": mm_locs}


def _fn_accepts_kw(fn: Any, name: str) -> bool:
    params = inspect.signature(fn).parameters
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _fn_accepts_mm_features(fn: Any) -> bool:
    return _fn_accepts_kw(fn, "mm_features")


def _supports_mm_commit(proposer: Any, method_name: str) -> bool:
    if MtpDraftRunnerBase in type(proposer).__mro__ and proposer.supports_multimodal_commit is not None:
        return bool(proposer.supports_multimodal_commit)
    names = dir(proposer)
    if method_name == "commit":
        if "commit" not in names:
            return False
        return _fn_accepts_mm_features(proposer.commit)
    if "commit_and_propose_device" in names:
        is_base_stub = (
            MtpDraftRunnerBase in type(proposer).__mro__
            and type(proposer).commit_and_propose_device is MtpDraftRunnerBase.commit_and_propose_device
        )
        if not is_base_stub:
            return _fn_accepts_mm_features(proposer.commit_and_propose_device)
    if "commit_and_propose" in names:
        return _fn_accepts_mm_features(proposer.commit_and_propose)
    return False


def _resolve_commit_mm_kwargs(proposer: Any, inputs: Mapping[str, Any], method_name: str) -> Dict[str, Any]:
    mm_kw = _extract_commit_mm_kwargs(inputs)
    if mm_kw and not _supports_mm_commit(proposer, method_name):
        raise WorkerRequestError(
            f"mtp_{method_name} received multimodal features for proposer {type(proposer).__name__}, "
            "which does not support multimodal MTP commit"
        )
    return mm_kw


def mtp_commit_from_payload(
    proposer: Any, inputs: Mapping[str, Any],
    hidden_from_wire: Callable[[bytes, List[int]], Any] = mtp_hidden_from_wire,
    hidden_to_wire: Callable[[Any], Tuple[bytes, str, List[int]]] = mtp_hidden_to_wire,
    concat_rows: Callable[[Sequence[Any]], Any] = mtp_concat_rows,
) -> Dict[str, Any]:
    """Decode wire payload, execute ``proposer.commit``, and re-encode outputs."""
    if proposer is None:
        raise NotImplementedError(_MTP_OFF.format(what="mtp_commit"))
    validate_mtp_wire_keys(inputs, _COMMIT_KEYS, "mtp_commit")
    acc, paired, tables, kv_lens = _unpack_commit_inputs(inputs, hidden_from_wire)
    mm_kw = _resolve_commit_mm_kwargs(proposer, inputs, "commit")
    want_last = bool(inputs["last_only_rows"]) if "last_only_rows" in inputs else False
    use_last = want_last and ("commit" in dir(proposer)) and _fn_accepts_kw(proposer.commit, "last_only_rows")
    c_kw = {**mm_kw, "last_only_rows": True} if use_last else mm_kw
    res, skip = proposer.commit(acc, paired, tables, kv_lens, **c_kw), _proposer_bool(proposer, SKIP_WIRE_HIDDENS_ATTR)
    if use_last:
        out: Dict[str, Any] = {
            "hidden_lens": [len(r) for r in acc], "first_proposal": [int(v) for v in res.first_proposal],
            "wire_hiddens_skipped": True, "last_only_rows_used": True, "last_hidden": hidden_to_wire(res.last_hidden),
        }
        if res.multi_hiddens is not None:
            out["last_multi_hidden"] = hidden_to_wire(concat_rows([m[-1:] for m in res.multi_hiddens]))
        return out
    hw = _zero_wire([sum(len(r) for r in acc), _tensor_shape(res.last_hidden)[-1]]) if skip else _encode_rows(res.hiddens, concat_rows, hidden_to_wire)
    out = {"hiddens": hw, "hidden_lens": [len(r) for r in acc], "first_proposal": [int(v) for v in res.first_proposal], "last_hidden": hidden_to_wire(res.last_hidden)}
    multi = res.multi_hiddens
    if multi is not None and not skip:
        out["multi_hiddens"] = _encode_rows(multi, concat_rows, hidden_to_wire)
    return out


def mtp_commit_and_propose_from_payload(
    proposer: Any, inputs: Mapping[str, Any],
    hidden_from_wire: Callable[[bytes, List[int]], Any] = mtp_hidden_from_wire,
    hidden_to_wire: Callable[[Any], Tuple[bytes, str, List[int]]] = mtp_hidden_to_wire,
    concat_rows: Callable[[Sequence[Any]], Any] = mtp_concat_rows,
) -> Dict[str, Any]:
    """Execute fused commit(N)+propose(N+1) round from wire payload."""
    if proposer is None:
        raise NotImplementedError(_MTP_OFF.format(what="mtp_commit_and_propose"))
    validate_mtp_wire_keys(inputs, _ROUND_KEYS, "mtp_commit_and_propose")
    acc, paired, tables, kv_lens = _unpack_commit_inputs(inputs, hidden_from_wire)
    mm_kw = _resolve_commit_mm_kwargs(proposer, inputs, "commit_and_propose")
    num_tokens = int(inputs[MTP_INPUT_NUM_TOKENS])
    cap_kw = {**mm_kw, **({"defer_ids": True} if _proposer_bool(proposer, DEFER_ROUND_IDS_ATTR) else {})}
    res = proposer.commit_and_propose(acc, paired, tables, kv_lens, num_tokens, **cap_kw)
    skip, skip_last = _proposer_bool(proposer, SKIP_WIRE_HIDDENS_ATTR), _proposer_bool(proposer, SKIP_ROUND_LAST_HIDDEN_ATTR)
    hw = _zero_wire([sum(len(r) for r in acc), _tensor_shape(res.last_hidden)[-1]]) if skip else _encode_rows(res.hiddens, concat_rows, hidden_to_wire)
    step_h = res.step_hiddens[0] if (num_tokens == 1 and type(res.step_hiddens) in (list, tuple) and len(res.step_hiddens) == 1) else res.step_hiddens
    dh = _zero_wire(_tensor_shape(step_h)) if skip else hidden_to_wire(step_h)
    dev_ids = res.draft_ids_device
    d_toks = _ids_to_rows(dev_ids if dev_ids is not None else res.draft_tokens)
    return {
        "hiddens": hw, "hidden_lens": [len(r) for r in acc],
        "last_hidden": _zero_wire(_tensor_shape(res.last_hidden)) if skip_last else hidden_to_wire(res.last_hidden),
        "first_proposal": [r[0] for r in d_toks] if dev_ids is not None else [int(v) for v in res.first_proposal],
        "draft_tokens": d_toks, "draft_hiddens": dh, "kv_lens_after": [int(v) for v in res.kv_lens_after],
    }


def _mtp_rms_norm(x: Any, weight: Any, eps: float, *, zero_centered: bool, jnp: Any, lax: Any) -> Any:
    xf = jnp.asarray(x, dtype=jnp.float32)
    inv, w = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps)), jnp.asarray(weight)
    return (xf * inv * (jnp.float32(1.0) + w.astype(jnp.float32))).astype(x.dtype) if zero_centered else (xf * inv).astype(x.dtype) * w.astype(x.dtype)


def mtp_fuse_hidden_embed(
    embed_vec: Any, hidden_vec: Any, enorm_w: Any, hnorm_w: Any, eh_proj: Any, *,
    eps: float = 1e-6, embed_first: bool = True, zero_centered: bool = False, jnp: Any = None, lax: Any = None,
) -> Any:
    """Fuse normalized token embedding and hidden state via ``eh_proj`` using ``lax.rsqrt``."""
    if jnp is None or lax is None:
        import jax.lax as _lax, jax.numpy as _jnp
        jnp, lax = (_jnp if jnp is None else jnp), (_lax if lax is None else lax)
    e, h = jnp.asarray(embed_vec), jnp.asarray(hidden_vec)
    e_n = _mtp_rms_norm(e, enorm_w, eps, zero_centered=zero_centered, jnp=jnp, lax=lax)
    h_n = _mtp_rms_norm(h.astype(e.dtype), hnorm_w, eps, zero_centered=zero_centered, jnp=jnp, lax=lax)
    cat = jnp.concatenate([e_n, h_n] if embed_first else [h_n, e_n], axis=-1)
    return cat @ jnp.asarray(eh_proj, dtype=cat.dtype).T


def mtp_greedy_sample_chunked(hiddens: Any, lm_head: Any, *, chunk_rows: int = 4096) -> List[int]:
    """Compiled static-graph chunked greedy argmax on JAX (host NumPy fallback ONLY for ndarrays)."""
    from rtp_llm.tpu.worker.modules.base import sampling
    ids = sampling.compiled_greedy_sample_chunked(hiddens, lm_head, chunk_rows=chunk_rows)
    if _is_jax_array(ids):
        import jax
        return [int(v) for v in jax.device_get(ids).tolist()]
    return [int(v) for v in ids.tolist()]


def compiled_mtp_propose_steps(
    step_body_fn: Callable[..., Tuple[Any, Any]],
    lm_head: Any,
    seed_tokens: Any,
    seed_hiddens: Any,
    draft_kv: Any,
    base_kv_lens: Any,
    block_tables: Any,
    num_steps: int,
    *,
    weights: Any = None,
    chunk_rows: int = 4096,
    donate_kv: bool = True,
    cache_key: Any = None,
    out_shardings: Any = None,
    extra_compiler_options: Optional[Mapping[str, str]] = None,
) -> Tuple[Any, Any, Any]:
    """Compile K autoregressive MTP draft steps + chunked greedy sampling into ONE XLA graph (zero host sync)."""
    import jax, jax.lax as lax, jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import aot_compile
    k_steps, c_rows = max(0, int(num_steps)), max(1, int(chunk_rows))
    ck = ("mtp_propose_steps", cache_key if cache_key is not None else id(step_body_fn), k_steps, c_rows, bool(donate_kv), None if out_shardings is None else id(out_shardings))
    if ck in _MTP_GRAPH_CACHE:
        fn = _MTP_GRAPH_CACHE[ck]
    else:
        def _graph(s_toks: Any, s_hid: Any, kv_in: Any, lm_w: Any, b_kvl: Any, tbl: Any, w_in: Any) -> Tuple[Any, Any, Any]:
            st = jnp.asarray(s_toks, dtype=jnp.int32)
            sh = jnp.asarray(s_hid)
            batch, hidden = int(sh.shape[0]), int(sh.shape[1])
            ids_buf = jnp.zeros((batch, k_steps + 1), dtype=jnp.int32).at[:, 0].set(st)
            hid_buf = jnp.zeros((batch, k_steps, hidden), dtype=sh.dtype)
            if k_steps == 0:
                return ids_buf, hid_buf, kv_in
            bk = jnp.asarray(b_kvl, dtype=jnp.int32)
            bt = jnp.asarray(tbl, dtype=jnp.int32)

            def _step(si: Any, carry: Tuple[Any, Any, Any, Any, Any]) -> Tuple[Any, Any, Any, Any, Any]:
                cur_t, cur_h, cur_kv, ids_acc, hid_acc = carry
                kvl = bk + si + jnp.int32(1)
                nxt_h, nxt_kv = step_body_fn(cur_t, kvl, cur_h, kvl, bt, cur_kv, w_in)
                nxt_t = sampling.greedy_sample_chunked_jax(nxt_h, lm_w, chunk_rows=c_rows)
                return nxt_t, nxt_h, nxt_kv, ids_acc.at[:, si + 1].set(nxt_t), hid_acc.at[:, si, :].set(nxt_h)

            _, _, kv_out, ids_out, hid_out = lax.fori_loop(0, k_steps, _step, (st, sh, kv_in, ids_buf, hid_buf))
            return ids_out, hid_out, kv_out

        jit_kw: Dict[str, Any] = {}
        if donate_kv:
            jit_kw["donate_argnums"] = (2,)
        if out_shardings is not None:
            jit_kw["out_shardings"] = out_shardings
        fn = _MTP_GRAPH_CACHE.setdefault(ck, aot_compile.step_jit(jax, extra_compiler_options=extra_compiler_options, **jit_kw)(_graph))
    return fn(seed_tokens, seed_hiddens, draft_kv, lm_head, base_kv_lens, block_tables, weights)


def compiled_mtp_commit_and_propose(
    commit_body_fn: Callable[..., Tuple[Any, Any]],
    step_body_fn: Callable[..., Tuple[Any, Any]],
    lm_head: Any,
    accepted_tokens: Any,
    paired_hiddens: Any,
    commit_positions: Any,
    commit_cu_q: Any,
    commit_kv_lens: Any,
    commit_last_indices: Any,
    draft_kv: Any,
    block_tables: Any,
    num_tokens: int,
    *,
    weights: Any = None,
    chunk_rows: int = 4096,
    donate_kv: bool = True,
    cache_key: Any = None,
    out_shardings: Any = None,
    extra_compiler_options: Optional[Mapping[str, str]] = None,
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Compile commit + first proposal + K-1 propose steps + sampling into ONE XLA graph (zero host sync)."""
    import jax, jax.lax as lax, jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import aot_compile
    n_tok, c_rows = max(1, int(num_tokens)), max(1, int(chunk_rows))
    k_steps = n_tok - 1
    ck = ("mtp_commit_and_propose", cache_key if cache_key is not None else (id(commit_body_fn), id(step_body_fn)), n_tok, c_rows, bool(donate_kv), None if out_shardings is None else id(out_shardings))
    if ck in _MTP_GRAPH_CACHE:
        fn = _MTP_GRAPH_CACHE[ck]
    else:
        def _graph(acc_t: Any, p_hid: Any, pos: Any, cu_q: Any, kvl_c: Any, last_i: Any, kv_in: Any, tbl: Any, lm_w: Any, w_in: Any) -> Tuple[Any, Any, Any, Any, Any, Any]:
            c_hid, kv_mid = commit_body_fn(acc_t, pos, p_hid, cu_q, kvl_c, tbl, kv_in, w_in)
            last_h = c_hid[jnp.asarray(last_i, dtype=jnp.int32)]
            first_t = sampling.greedy_sample_chunked_jax(last_h, lm_w, chunk_rows=c_rows)
            batch, hidden = int(last_h.shape[0]), int(last_h.shape[1])
            ids_buf = jnp.zeros((batch, n_tok), dtype=jnp.int32).at[:, 0].set(first_t)
            hid_buf = jnp.zeros((batch, k_steps, hidden), dtype=last_h.dtype)
            if k_steps == 0:
                return c_hid, first_t, last_h, ids_buf, hid_buf, kv_mid
            bk = jnp.asarray(kvl_c, dtype=jnp.int32)
            bt = jnp.asarray(tbl, dtype=jnp.int32)

            def _step(si: Any, carry: Tuple[Any, Any, Any, Any, Any]) -> Tuple[Any, Any, Any, Any, Any]:
                cur_t, cur_h, cur_kv, ids_acc, hid_acc = carry
                kvl = bk + si + jnp.int32(1)
                nxt_h, nxt_kv = step_body_fn(cur_t, kvl, cur_h, kvl, bt, cur_kv, w_in)
                nxt_t = sampling.greedy_sample_chunked_jax(nxt_h, lm_w, chunk_rows=c_rows)
                return nxt_t, nxt_h, nxt_kv, ids_acc.at[:, si + 1].set(nxt_t), hid_acc.at[:, si, :].set(nxt_h)

            _, _, kv_out, ids_out, hid_out = lax.fori_loop(0, k_steps, _step, (first_t, last_h, kv_mid, ids_buf, hid_buf))
            return c_hid, first_t, last_h, ids_out, hid_out, kv_out

        jit_kw: Dict[str, Any] = {}
        if donate_kv:
            jit_kw["donate_argnums"] = (6,)
        if out_shardings is not None:
            jit_kw["out_shardings"] = out_shardings
        fn = _MTP_GRAPH_CACHE.setdefault(ck, aot_compile.step_jit(jax, extra_compiler_options=extra_compiler_options, **jit_kw)(_graph))
    return fn(accepted_tokens, paired_hiddens, commit_positions, commit_cu_q, commit_kv_lens, commit_last_indices, draft_kv, block_tables, lm_head, weights)


def mtp_propose_loop(
    step_fn: Callable[..., Any], greedy_fn: Callable[[Any], Sequence[int]], tokens: Sequence[int], kv_state: DraftKVState,
    num_tokens: int, *, return_logits: bool = False, logits_fn: Optional[Callable[[Any], Any]] = None,
) -> MtpProposalResult:
    """Generic autoregressive MTP propose loop producing ``[seed] + drafted`` tokens."""
    p, batch = int(num_tokens), len(tokens)
    if p < 1:
        raise ValueError(f"num_tokens must be >= 1, got {num_tokens!r}")
    tables, base = [[int(b) for b in r] for r in kv_state.block_tables], [int(x) for x in kv_state.draft_kv_lens]
    if len(tables) != batch or len(base) != batch or kv_state.seed_hiddens is None:
        raise ValueError(f"invalid kv_state for batch={batch}")
    seed_h, seed_shp = kv_state.seed_hiddens, _tensor_shape(kv_state.seed_hiddens)
    if len(seed_shp) != 2 or seed_shp[0] != batch:
        raise ValueError(f"seed_hiddens shape {seed_shp} incompatible with batch={batch}")
    if kv_state.num_pages is not None and any(not 0 <= b < int(kv_state.num_pages) for r in tables for b in r):
        raise ValueError(f"draft block out of range [0, {kv_state.num_pages})")
    cur_t, cur_h, steps, cu_q = [int(t) for t in tokens], seed_h, p - 1, list(range(batch + 1))
    cols: List[List[int]] = [[] for _ in range(batch)]
    s_hid, s_log = [], []
    for step in range(steps):
        kvl = [base[i] + step + 1 for i in range(batch)]
        out = step_fn(cur_t, kvl, cur_h, cu_q, kvl, tables, step)
        hid, s_ids = out if (type(out) is tuple and len(out) == 2) else (out, None)
        nxt = [int(v) for v in (greedy_fn(hid) if s_ids is None else _ids_to_rows([s_ids])[0])]
        s_hid.append(hid)
        if return_logits and logits_fn is not None:
            s_log.append(logits_fn(hid))
        for i in range(batch):
            cols[i].append(nxt[i])
        cur_t, cur_h = nxt, hid
    rows, is_jax = [[int(t)] + cols[i] for i, t in enumerate(tokens)], _is_jax_array(seed_h)
    if is_jax:
        import jax.numpy as xp
        z_dt, t_dt = seed_h.dtype, xp.int32
    else:
        import numpy as xp
        z_dt, t_dt = xp.float32, xp.int64
    h_out = _stack_arrs(s_hid, is_jax, axis=1) if steps else xp.zeros((batch, 0, seed_shp[1]), dtype=z_dt)
    return MtpProposalResult(xp.asarray(rows, dtype=t_dt), h_out, [base[i] + steps for i in range(batch)], _stack_arrs(s_log, is_jax, axis=1) if (steps and s_log) else None)


def mtp_commit_dispatch(
    forward_fn: Callable[..., Any], greedy_fn: Callable[[Any], Sequence[int]], accepted_tokens: Sequence[Sequence[int]],
    paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], *,
    decode_first: bool = True, mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
) -> MtpCommitResult:
    """Ragged MTP commit dispatcher with decode-first ordering and inverse scatter."""
    acc = [[int(t) for t in r] for r in accepted_tokens]
    if not acc or any(not r for r in acc):
        raise ValueError("accepted_tokens must be a non-empty ragged sequence of non-empty rows")
    batch, a_lens, tables, base = len(acc), [len(r) for r in acc], [[int(b) for b in r] for r in block_tables], [int(x) for x in draft_kv_lens]
    if len(tables) != batch or len(base) != batch:
        raise ValueError(f"block_tables/draft_kv_lens batch mismatch ({len(tables)}/{len(base)} vs {batch})")
    paired = flatten_paired_hiddens(paired_hiddens)
    if _tensor_shape(paired)[0] != sum(a_lens):
        raise ValueError(f"paired_hiddens rows {_tensor_shape(paired)[0]} != accepted total {sum(a_lens)}")
    bounds = [0]
    for al in a_lens:
        bounds.append(bounds[-1] + al)
    order = ([i for i in range(batch) if a_lens[i] == 1] + [i for i in range(batch) if a_lens[i] > 1]) if decode_first else list(range(batch))
    flat_t, pos, cu_q, kv_lens = [], [], [0], []
    for i in order:
        pos.extend(base[i] + j + 1 for j in range(a_lens[i]))
        flat_t.extend(acc[i])
        cu_q.append(cu_q[-1] + a_lens[i])
        kv_lens.append(base[i] + a_lens[i])
    fwd_mm_kw: Dict[str, Any] = {}
    if mm_features:
        from rtp_llm.tpu.worker.modules.base.multimodal import rebase_mm_features_for_slices
        flat_mm_feats, flat_mm_locs = rebase_mm_features_for_slices(
            mm_features, mm_feature_locs, [(bounds[i], bounds[i + 1]) for i in order]
        )
        if flat_mm_feats:
            fwd_mm_kw = {"mm_features": flat_mm_feats, "mm_feature_locs": flat_mm_locs}
    fwd = forward_fn(flat_t, pos, mtp_concat_rows([paired[bounds[i] : bounds[i + 1]] for i in order]), cu_q, kv_lens, [tables[i] for i in order], sum(1 for i in order if a_lens[i] == 1), **fwd_mm_kw)
    hidden, step_ids, multi_flat = fwd if (type(fwd) is tuple and len(fwd) == 3) else ((fwd[0], fwd[1], None) if (type(fwd) is tuple and len(fwd) == 2) else (fwd, None, None))
    hiddens, last_s, last_r = [None] * batch, [None] * batch, [None] * batch
    multi_h: Optional[List[Any]] = [None] * batch if multi_flat is not None else None
    for idx_p, i in enumerate(order):
        lo, hi = cu_q[idx_p], cu_q[idx_p + 1]
        seg = hidden[lo:hi]
        hiddens[i], last_s[i] = seg, seg[-1]
        if multi_h is not None:
            multi_h[i], last_r[i] = multi_flat[lo:hi], multi_flat[lo:hi][-1]
        else:
            last_r[i] = seg[-1]
    is_jax = _is_jax_array(hidden)
    last_hidden, sample_b = _stack_arrs(last_r, is_jax), _stack_arrs(last_s, is_jax)
    if step_ids is not None:
        raw_ids, first = _ids_to_rows([step_ids])[0], [0] * batch
        for idx_p, i in enumerate(order):
            first[i] = int(raw_ids[idx_p])
    else:
        first = [int(v) for v in greedy_fn(sample_b)]
    return MtpCommitResult(hiddens, first, last_hidden, multi_h, a_lens)


def align_array_to_ref(arr: Any, ref: Any, jax_mod: Any = None) -> Any:
    """Align a replicated or multi-device JAX array onto ``ref``'s single device with zero host sync."""
    if ref is None or not _is_jax_array(arr) or not _is_jax_array(ref):
        return arr
    r_devs = tuple(ref.devices())
    a_devs = tuple(arr.devices())
    if len(r_devs) != 1 or (len(a_devs) == 1 and a_devs[0] == r_devs[0]):
        return arr
    d0 = r_devs[0]
    shards = arr.addressable_shards
    if shards and tuple(int(d) for d in shards[0].data.shape) == tuple(int(d) for d in arr.shape):
        hit = next((s.data for s in shards if s.device == d0), shards[0].data)
        if hit.device == d0:
            return hit
        jm = jax_mod
        if jm is None:
            import jax as jm
        return jm.device_put(hit, d0)
    jm = jax_mod
    if jm is None:
        import jax as jm
    return jm.device_put(arr, d0)


def pack_block_tables_np(block_tables: Sequence[Sequence[int]]) -> Any:
    """Pack ragged per-sequence draft block tables into a contiguous ``[B, max_pps]`` int32 array."""
    import numpy as np
    n_seq = len(block_tables)
    pps = max(1, max((len(r) for r in block_tables), default=1))
    out = np.zeros((n_seq, pps), dtype=np.int32)
    for i, row in enumerate(block_tables):
        if row:
            out[i, : len(row)] = [int(b) for b in row[:pps]]
    return out


def build_commit_batch_meta(
    accepted_tokens: Sequence[Sequence[int]],
    draft_kv_lens: Sequence[int],
) -> Tuple[List[int], List[int], List[int], List[int], List[int], List[int]]:
    """Build flattened MTP commit metadata ``(flat_tokens, positions, cu_q, kv_lens_after, last_indices, accepted_lens)``."""
    acc = [[int(t) for t in row] for row in accepted_tokens]
    if not acc or any(not row for row in acc):
        raise ValueError("accepted_tokens must be a non-empty ragged sequence of non-empty rows")
    batch = len(acc)
    base = [int(x) for x in draft_kv_lens]
    if len(base) != batch:
        raise ValueError(f"draft_kv_lens batch mismatch ({len(base)} vs {batch})")
    a_lens = [len(row) for row in acc]
    flat_t: List[int] = []
    pos: List[int] = []
    cu_q: List[int] = [0]
    kv_lens: List[int] = []
    last_i: List[int] = []
    for i in range(batch):
        al = a_lens[i]
        pos.extend(base[i] + j + 1 for j in range(al))
        flat_t.extend(acc[i])
        cu_q.append(cu_q[-1] + al)
        kv_lens.append(base[i] + al)
        last_i.append(cu_q[-1] - 1)
    return flat_t, pos, cu_q, kv_lens, last_i, a_lens


def split_rows_compiled(
    arr: Any,
    cu_q: Sequence[int],
    *,
    cache: Optional[Dict[Any, Any]] = None,
) -> List[Any]:
    """Split a 2D device array by ``cu_q`` boundaries inside one cached ``step_jit`` executable."""
    import jax
    from rtp_llm.tpu.worker.runtime import aot_compile
    bounds = tuple((int(cu_q[i]), int(cu_q[i + 1])) for i in range(len(cu_q) - 1))
    store = _MTP_GRAPH_CACHE if cache is None else cache
    ck = ("split_rows", tuple(int(d) for d in arr.shape), arr.dtype, bounds)
    if ck in store:
        fn = store[ck]
    else:
        fn = store.setdefault(
            ck,
            aot_compile.step_jit(jax)(lambda a, _b=bounds: tuple(a[lo:hi] for lo, hi in _b)),
        )
    return list(fn(arr))


class MtpDraftRunnerBase:
    """Reusable pure-JAX base class for MTP draft proposers."""
    pool: Any = None
    _step_jits: Optional[Dict[Any, Any]] = None
    skip_wire_hiddens = defer_round_ids = skip_round_last_hidden = False
    supports_multimodal_commit: Optional[bool] = False

    def pack_block_tables(self, block_tables: Sequence[Sequence[int]]) -> Any:
        return pack_block_tables_np(block_tables)

    def split_rows_compiled(self, arr: Any, cu_q: Sequence[int]) -> List[Any]:
        cache = self._step_jits
        return split_rows_compiled(arr, cu_q, cache=cache if type(cache) is dict else None)

    def sample_tokens_with_lm_head(
        self,
        hiddens: Any,
        lm_head: Any,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        rng_key: Any = None,
        chunk_rows: int = 4096,
    ) -> Any:
        from rtp_llm.tpu.worker.modules.base import sampling
        if float(temperature) <= 0.0:
            return sampling.compiled_greedy_sample_chunked(hiddens, lm_head, chunk_rows=chunk_rows)
        return sampling.compiled_sample_tokens(
            hiddens,
            lm_head,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rng_key=rng_key,
            chunk_rows=chunk_rows,
        )

    def draft_step_forward(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], step: int) -> Any:
        raise NotImplementedError

    def draft_commit_forward(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], decode_end: int) -> Any:
        return self.draft_step_forward(token_ids, positions, paired_hiddens, cu_q, kv_lens, block_tables, 0)

    def greedy_sample(self, hiddens: Any) -> Sequence[int]:
        raise NotImplementedError

    def compute_logits(self, hiddens: Any) -> Any:
        raise NotImplementedError

    def propose(self, tokens: Sequence[int], kv_state: DraftKVState, num_tokens: int, return_logits: bool = False) -> MtpProposalResult:
        return mtp_propose_loop(self.draft_step_forward, self.greedy_sample, tokens, kv_state, num_tokens, return_logits=return_logits, logits_fn=self.compute_logits if return_logits else None)

    def commit(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any,
        block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], *,
        mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> MtpCommitResult:
        return mtp_commit_dispatch(
            self.draft_commit_forward, self.greedy_sample, accepted_tokens, paired_hiddens, block_tables, draft_kv_lens,
            mm_features=mm_features, mm_feature_locs=mm_feature_locs,
        )

    def commit_and_propose_device(self, *args: Any, **kwargs: Any) -> Optional[Tuple[Any, ...]]:
        """Optional zero-host-sync device round hook; override in proposers that expose device-resident outputs."""
        del args, kwargs
        return None

    def commit_and_propose(
        self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any,
        block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *,
        defer_ids: bool = False, mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> MtpRoundResult:
        _ = defer_ids
        mm_kw = {"mm_features": mm_features, "mm_feature_locs": mm_feature_locs} if mm_features else {}
        c_res = self.commit(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, **mm_kw)
        st = DraftKVState([[int(b) for b in r] for r in block_tables], [int(draft_kv_lens[i]) + len(accepted_tokens[i]) for i in range(len(accepted_tokens))], c_res.last_hidden)
        p_res = self.propose(c_res.first_proposal, st, num_tokens)
        return MtpRoundResult(c_res.hiddens, list(c_res.first_proposal), c_res.last_hidden, p_res.draft_tokens, p_res.step_hiddens, list(p_res.kv_lens_after), multi_hiddens=c_res.multi_hiddens, hidden_lens=c_res.hidden_lens)


from rtp_llm.tpu.worker.modules.speculative.mtp_mixin import MtpRunnerMixin  # noqa: E402
