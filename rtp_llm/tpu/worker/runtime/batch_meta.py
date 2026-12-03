# -*- coding: utf-8 -*-
"""Shared config gating, forward/decode batch metadata, bucket, chunking, and last-token helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    DTYPE_ITEMSIZE,
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
    WorkerRequestError,
)

__all__ = [
    "INPUT_REQUEST_IDS",
    "PROV_CONFIG",
    "PROV_DEFAULT",
    "PROV_ENV",
    "BoolResolution",
    "ErrorFactory",
    "ForwardFront",
    "PoolGeometry",
    "StaticSegment",
    "as_bool",
    "cache_block_tail",
    "cache_block_valid_count",
    "choose_bucket",
    "chunk_gate_triggers",
    "chunk_round_widths",
    "decode_first_order",
    "explicit_row_request_ids",
    "fresh_request_rows",
    "infer_positions",
    "last_token_indices",
    "maybe_slice_last_token_device",
    "pick_bucket",
    "plan_static_segments",
    "positive_buckets",
    "prefill_chunk_rounds",
    "reassemble_batch_rows",
    "reassemble_chunk_rows",
    "request_row_keys",
    "resolve_flag",
    "rid_key",
    "unpermute_wire_resp",
    "validate_forward_batch",
    "validate_forward_meta",
]

INPUT_REQUEST_IDS = "request_ids"
_RID_BASE = 1 << 62
_TRUE_TOKENS = frozenset(("1", "true"))
_FALSE_TOKENS = frozenset(("0", "false"))
PROV_ENV = "env"
PROV_CONFIG = "config"
PROV_DEFAULT = "default"
ErrorFactory = Callable[[str], Exception]


class BoolResolution(NamedTuple):
    value: bool
    provenance: str
    key: str


class StaticSegment(NamedTuple):
    flag: Any
    start: int
    end: int


@dataclass
class ForwardFront:
    inputs: Dict[str, Any]
    mode: str
    token_ids: List[int]
    positions: List[int]
    cu_q: List[int]
    seq_lens: List[int]
    block_tables: List[List[int]]
    q_lens: Optional[List[int]]
    num_seqs: int
    total_tokens: int


@dataclass(frozen=True)
class PoolGeometry:
    page_tokens: int
    num_blocks: int
    tag: Optional[str] = None


def as_bool(value: Any, key: str) -> bool:
    vt = type(value)
    if vt is bool:
        return value
    if vt is str:
        tok = value.strip().lower()
        if tok in _TRUE_TOKENS:
            return True
        if tok in _FALSE_TOKENS:
            return False
    elif vt is int and value in (0, 1):
        return bool(value)
    raise ValueError(f"{key} must be bool/1/0/true/false, got {value!r}")


def resolve_flag(
    cfg_map: Optional[Mapping[str, Any]],
    key: str,
    *,
    default: bool = False,
    env_key: Optional[str] = None,
    env_overrides: bool = True,
    env_strict: bool = True,
) -> BoolResolution:
    raw_env = os.environ[env_key] if (env_key is not None and env_key in os.environ) else None
    env_on = None if not raw_env else (as_bool(raw_env, f"env {env_key}") if env_strict else (raw_env == "1"))
    if env_overrides and env_on is not None:
        return BoolResolution(env_on, PROV_ENV, key)
    if cfg_map is not None and key in cfg_map:
        cfg_on = False if cfg_map[key] is None else as_bool(cfg_map[key], key)
        cfg_prov = PROV_CONFIG
    else:
        cfg_on = default
        cfg_prov = PROV_DEFAULT
    if env_overrides:
        return BoolResolution(cfg_on, cfg_prov, key)
    if cfg_on:
        return BoolResolution(True, cfg_prov, key)
    if env_on:
        return BoolResolution(True, PROV_ENV, key)
    return BoolResolution(False, cfg_prov, key)


def positive_buckets(raw: Any, key: str = "buckets") -> Tuple[int, ...]:
    if raw is None:
        return ()
    if type(raw) not in (list, tuple) or not raw:
        raise ValueError(f"{key} must be a non-empty sequence of positive ints, got {raw!r}")
    out = []
    for item in raw:
        if type(item) is not int or item < 1:
            raise ValueError(f"{key} contains invalid bucket {item!r}")
        out.append(int(item))
    return tuple(sorted(set(out)))


def pick_bucket(actual: int, buckets: Sequence[int], *, align: int = 1, label: str = "batch") -> int:
    a = max(1, int(align))
    need = ((max(1, int(actual)) + a - 1) // a) * a if a > 1 else max(1, int(actual))
    for b in sorted(int(v) for v in buckets):
        if b >= need and b % a == 0:
            return b
    if not buckets:
        return need
    raise ValueError(f"{label}={actual} (aligned={need}) exceeds max bucket {max(buckets)}")


choose_bucket = pick_bucket


def decode_first_order(q_lens: Sequence[int]) -> Optional[List[int]]:
    order = [i for i, q in enumerate(q_lens) if int(q) == 1] + [i for i, q in enumerate(q_lens) if int(q) != 1]
    return None if order == list(range(len(q_lens))) else order


def unpermute_wire_resp(resp: Dict[str, Any], order: Optional[Sequence[int]], orig_cu: Sequence[int]) -> Dict[str, Any]:
    if order is None:
        return resp
    perm = [t for i in order for t in range(int(orig_cu[i]), int(orig_cu[i + 1]))]
    inv = [0] * len(perm)
    for dst, src in enumerate(perm):
        inv[src] = dst
    hs = resp["hidden_states"] if "hidden_states" in resp else None
    if type(hs) is tuple and len(hs) == 3 and type(hs[0]) in (bytes, bytearray, memoryview):
        raw_b, dt, shp = bytes(hs[0]), hs[1], hs[2]
        rows = int(shp[0])
        if rows != len(inv) or rows <= 0:
            return resp
        dt_sz = DTYPE_ITEMSIZE[str(dt)] if str(dt) in DTYPE_ITEMSIZE else 2
        rb = len(raw_b) // rows if len(raw_b) % rows == 0 else int(shp[1]) * dt_sz
        return {**resp, "hidden_states": (b"".join(raw_b[s * rb : (s + 1) * rb] for s in inv), dt, [int(d) for d in shp])}
    return resp


def last_token_indices(inputs: Mapping[str, Any], total_rows: int) -> Optional[List[int]]:
    if not (INPUT_LAST_TOKEN_ONLY in inputs and inputs[INPUT_LAST_TOKEN_ONLY]) or (INPUT_CAPTURE_AUX_HIDDEN in inputs and inputs[INPUT_CAPTURE_AUX_HIDDEN]):
        return None
    n_rows = int(total_rows)
    if n_rows <= 0:
        return []
    cu = inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else None
    if type(cu) in (list, tuple) and len(cu) >= 2:
        idx = [min(n_rows - 1, int(cu[i + 1]) - 1) for i in range(len(cu) - 1) if int(cu[i + 1]) > int(cu[i])]
        if idx:
            return idx
    return [n_rows - 1]


def maybe_slice_last_token_device(hidden_dev: Any, inputs: Mapping[str, Any], total_rows: Optional[int] = None) -> Any:
    n_rows = int(hidden_dev.shape[0]) if total_rows is None else int(total_rows)
    indices = last_token_indices(inputs, n_rows)
    if not indices:
        return hidden_dev
    import jax.numpy as jnp

    src = hidden_dev[:n_rows] if int(hidden_dev.shape[0]) != n_rows else hidden_dev
    return jnp.take(src, jnp.asarray(indices, dtype=jnp.int32), axis=0)


def infer_positions(cu_q: Sequence[int], seq_lens: Sequence[int]) -> List[int]:
    return [int(seq_lens[i]) + j for i in range(len(seq_lens)) for j in range(cu_q[i + 1] - cu_q[i])]


def validate_forward_meta(
    cu_q: Sequence[int],
    seq_lens: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    q_lens: Optional[Sequence[int]],
    mode: str,
    page_size: int,
    num_pages: int,
    total_tokens: Optional[int] = None,
) -> None:
    num_seqs = len(seq_lens)
    try:
        bad_geom = page_size <= 0 or num_pages <= 0
    except TypeError:
        raise WorkerRequestError(f"non-numeric pool geometry: page_size={page_size!r}, num_pages={num_pages!r}") from None
    if bad_geom:
        raise WorkerRequestError(f"invalid pool geometry: page_size={page_size!r}, num_pages={num_pages!r}")
    if len(cu_q) != num_seqs + 1 or cu_q[0] != 0 or (total_tokens is not None and cu_q[-1] != total_tokens):
        raise WorkerRequestError(f"cu_q_lens {cu_q!r} invalid for num_seqs={num_seqs}, total_tokens={total_tokens}")
    q_diff = [cu_q[i + 1] - cu_q[i] for i in range(num_seqs)]
    if q_lens is not None:
        try:
            expected = [int(q) for q in q_lens]
        except (TypeError, ValueError):
            raise WorkerRequestError(f"q_lens {q_lens!r} contains non-int element") from None
    else:
        expected = [1] * num_seqs if mode == MODE_DECODE else [int(x) for x in q_diff]
    if q_diff != expected:
        raise WorkerRequestError(f"q_lens {q_lens} disagrees with cu_q_lens diff {q_diff}")
    if len(block_tables) != num_seqs:
        raise WorkerRequestError(f"block_tables length {len(block_tables)} != num_seqs {num_seqs}")
    for i in range(num_seqs):
        kv_after = int(seq_lens[i]) + (q_diff[i] if mode != MODE_DECODE else 1)
        need, blocks = (kv_after + page_size - 1) // page_size, block_tables[i]
        if need > len(blocks):
            raise WorkerRequestError(f"seq {i}: need {need} pages (kv_after={kv_after}, page_size={page_size}), got {len(blocks)}")
        for b in blocks[:need]:
            if not 0 <= int(b) < num_pages:
                raise WorkerRequestError(f"seq {i}: block {b} out of range [0, {num_pages})")


def validate_forward_batch(
    inputs: Mapping[str, Any],
    pools: Sequence[PoolGeometry],
    *,
    error: ErrorFactory = WorkerRequestError,
) -> None:
    token_ids = inputs[INPUT_TOKEN_IDS]
    seq_lens = inputs[INPUT_SEQ_LENS]
    cu_q = inputs[INPUT_CU_SEQLENS]
    block_tables = inputs[INPUT_BLOCK_TABLES]
    num_seqs, total_tokens = len(seq_lens), len(token_ids)
    if num_seqs <= 0:
        raise error("empty batch (seq_lens is empty)")
    if len(cu_q) != num_seqs + 1 or cu_q[0] != 0 or cu_q[-1] != total_tokens:
        raise error(f"cu_q_lens {cu_q} disagrees with {num_seqs} seqs / {total_tokens} tokens")
    q_diff = [cu_q[i + 1] - cu_q[i] for i in range(num_seqs)]
    q_lens = inputs[INPUT_Q_LENS] if INPUT_Q_LENS in inputs else None
    if q_lens is not None and [int(q) for q in q_lens] != q_diff:
        raise error(f"q_lens {q_lens} != cu_q_lens diff {q_diff}")
    mode = inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE
    if mode == MODE_DECODE and any(q != 1 for q in q_diff):
        raise error(f"decode mode requires q_len == 1, got {q_diff}")
    if mode not in (MODE_DECODE, MODE_PREFILL, MODE_MIXED):
        raise error(f"mode must be prefill/decode/mixed, got {mode!r}")
    for i in range(num_seqs):
        kv_after, blocks = int(seq_lens[i]) + q_diff[i], block_tables[i]
        for pool in pools:
            tag_s = f"tag={pool.tag}, " if pool.tag is not None else ""
            need = -(-kv_after // pool.page_tokens)
            if need > len(blocks):
                raise error(f"seq {i} needs {need} pages (kv_after={kv_after}, {tag_s}page_tokens={pool.page_tokens}), got {len(blocks)}")
            for b in blocks[:need]:
                if not 0 <= int(b) < pool.num_blocks:
                    raise error(f"seq {i} page {b} out of range ({tag_s}num_blocks={pool.num_blocks})")


def chunk_round_widths(q: int, chunk: int, min_round_tokens: int = 0) -> List[int]:
    q, chunk = int(q), int(chunk)
    if q <= chunk:
        return [q]
    rounds = -(-q // chunk)
    while rounds > 1 and q - (rounds - 1) * chunk <= min_round_tokens:
        rounds -= 1
    if rounds == 1:
        return [q]
    return [chunk] * (rounds - 1) + [q - chunk * (rounds - 1)]


def chunk_gate_triggers(inputs: Mapping[str, Any], chunk: int) -> bool:
    if type(chunk) is not int or chunk < 1:
        raise ValueError(f"chunk must be positive int, got {chunk!r}")
    if str(inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE) != MODE_PREFILL:
        return False
    q_raw = inputs[INPUT_Q_LENS] if INPUT_Q_LENS in inputs else None
    cu_raw = inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else None
    tok_raw = inputs[INPUT_TOKEN_IDS] if INPUT_TOKEN_IDS in inputs else None
    if q_raw is not None:
        q_all = [int(x) for x in q_raw]
    elif cu_raw is not None and len(cu_raw) >= 2:
        cu = [int(x) for x in cu_raw]
        q_all = [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]
    elif tok_raw is not None:
        q_all = [len(tok_raw)]
    else:
        return False
    if len(set(q_all)) != 1:
        return False
    total = len(tok_raw) if tok_raw is not None else sum(q_all)
    return bool(q_all) and (max(q_all) > chunk or total > chunk)


def prefill_chunk_rounds(
    cu_seqlens: Sequence[int],
    seq_lens: Sequence[int],
    chunk_tokens: int,
    *,
    min_round_tokens: int = 0,
) -> List[Tuple[List[int], List[int], List[int]]]:
    cu = [int(x) for x in cu_seqlens]
    n = len(cu) - 1
    if n < 1:
        return []
    q_lens = [cu[i + 1] - cu[i] for i in range(n)]
    if len(set(q_lens)) != 1:
        raise WorkerRequestError(f"prefill_chunk_rounds requires uniform q_lens, got {q_lens}")
    widths = chunk_round_widths(q_lens[0], int(chunk_tokens), min_round_tokens=int(min_round_tokens))
    rounds: List[Tuple[List[int], List[int], List[int]]] = []
    off = 0
    base = [int(s) for s in seq_lens]
    for w in widths:
        rounds.append(([s + off for s in base], [cu[i] + off for i in range(n)], [w] * n))
        off += w
    return rounds


def reassemble_chunk_rows(xp: Any, outs: Sequence[Any], num_seqs: int, widths: Sequence[int]) -> Any:
    rows = [out_r[widths[r] * s : widths[r] * (s + 1)] for s in range(num_seqs) for r, out_r in enumerate(outs)]
    return rows[0] if len(rows) == 1 else xp.concatenate(rows, axis=0)


def reassemble_batch_rows(xp: Any, outs: Sequence[Any]) -> Any:
    rows = list(outs)
    return rows[0] if len(rows) == 1 else xp.concatenate(rows, axis=0)


def plan_static_segments(flags_seq: Sequence[Any]) -> Tuple[StaticSegment, ...]:
    if not flags_seq:
        return ()
    out: List[StaticSegment] = []
    cur, start = flags_seq[0], 0
    for idx in range(1, len(flags_seq)):
        if flags_seq[idx] != cur:
            out.append(StaticSegment(cur, start, idx))
            cur, start = flags_seq[idx], idx
    out.append(StaticSegment(cur, start, len(flags_seq)))
    return tuple(out)


def rid_key(request_id: int) -> int:
    if type(request_id) is not int or not 0 <= request_id < _RID_BASE:
        raise ValueError(f"request_id must be int in [0, 2^62), got {request_id!r}")
    return _RID_BASE + int(request_id)


def fresh_request_rows(inputs: Mapping[str, Any]) -> List[int]:
    if (inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE) not in (MODE_PREFILL, MODE_MIXED):
        return []
    seq_lens = (inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else None) or []
    return [i for i, s in enumerate(seq_lens) if int(s) == 0]


def request_row_keys(inputs: Mapping[str, Any]) -> List[Optional[int]]:
    tables = (inputs[INPUT_BLOCK_TABLES] if INPUT_BLOCK_TABLES in inputs else None) or []
    seq_lens = (inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else None) or []
    return [
        (int(tables[i][0]) if int(tables[i][0]) >= 1 else None) if (i < len(tables) and tables[i]) else None
        for i in range(len(seq_lens))
    ]


def explicit_row_request_ids(inputs: Mapping[str, Any]) -> List[Optional[int]]:
    n = len((inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else None) or [])
    raw = inputs[INPUT_REQUEST_IDS] if INPUT_REQUEST_IDS in inputs else None
    if raw is None:
        return [None] * n
    if type(raw) not in (list, tuple) or len(raw) != n or any(v is not None and (type(v) is not int or v < 0) for v in raw):
        raise ValueError(f"{INPUT_REQUEST_IDS} must be list[int>=0|None] of length {n}, got {raw!r}")
    return [None if v is None else int(v) for v in raw]


def _row_kv_after(inputs: Mapping[str, Any], row_idx: int) -> Optional[int]:
    seq_lens = inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else None
    if type(seq_lens) not in (list, tuple) or not 0 <= int(row_idx) < len(seq_lens):
        return None
    idx = int(row_idx)
    q_lens = inputs[INPUT_Q_LENS] if INPUT_Q_LENS in inputs else None
    cu_q = inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else None
    if type(q_lens) in (list, tuple) and idx < len(q_lens):
        q_len = int(q_lens[idx])
    elif type(cu_q) in (list, tuple) and idx + 1 < len(cu_q):
        q_len = int(cu_q[idx + 1]) - int(cu_q[idx])
    elif str(inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE) == MODE_DECODE:
        q_len = 1
    else:
        return None
    return max(0, int(seq_lens[idx]) + q_len)


def cache_block_valid_count(inputs: Mapping[str, Any], row_idx: int, page_size: Optional[int]) -> Optional[int]:
    if page_size is None or int(page_size) <= 0:
        return None
    kv_after = _row_kv_after(inputs, row_idx)
    if kv_after is None:
        return None
    ps = int(page_size)
    return (kv_after + ps - 1) // ps


def cache_block_tail(
    inputs: Mapping[str, Any],
    tag: str,
    row_idx: int,
    *,
    page_size: Optional[int] = None,
    n_valid: Optional[int] = None,
) -> Optional[int]:
    cbt = inputs[INPUT_CACHE_BLOCK_TABLES] if INPUT_CACHE_BLOCK_TABLES in inputs else None
    if type(cbt) is not dict:
        return None
    tables = cbt[tag] if tag in cbt else None
    if type(tables) not in (list, tuple) or not 0 <= int(row_idx) < len(tables):
        return None
    row = tables[int(row_idx)]
    if type(row) not in (list, tuple):
        return None
    eff_n = max(0, int(n_valid)) if n_valid is not None else cache_block_valid_count(inputs, int(row_idx), page_size)
    if eff_n is not None:
        return next((int(b) for b in reversed(row[:eff_n]) if b is not None and int(b) >= 0), None)
    pos = next((int(b) for b in reversed(row) if b is not None and int(b) > 0), None)
    if pos is not None:
        return pos
    if len(row) == 1 and row[0] is not None and int(row[0]) == 0:
        kv_after = _row_kv_after(inputs, int(row_idx))
        if kv_after is not None and kv_after > 0:
            return 0
    return None
