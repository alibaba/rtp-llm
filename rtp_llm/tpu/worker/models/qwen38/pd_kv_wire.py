# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next native PD KV wire serialization, staging, and opaque tag helpers."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import logging
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import INPUT_CACHE_BLOCK_TABLES, INPUT_SEQ_LENS
from rtp_llm.tpu.worker.runtime import bf16_wire, kv_pools, pd_wire, spmd_mesh, spmd_runner

from . import pool_sharding, qsa_paged_attn, slot_lifecycle
from .batch_types import _np
from .config import TAG_GDN_STATE, TAG_INDEXER_K, TAG_QSA_KV
from .mtp_exec import TAG_DRAFT_KV

_MROPE_TAG_MAGIC = 0x4D525031
_LOGGER = logging.getLogger(__name__)
_STATE_TAGS: Tuple[str, ...] = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
_DRAFT_TAGS = frozenset({TAG_DRAFT_KV, "draft_indexer_kv", "draft_indexer_state"})
_NATIVE_TAGS = frozenset(set(_STATE_TAGS) | {TAG_GDN_STATE, "indexer_kv"} | set(_DRAFT_TAGS))
_IDX_FP8_WRITE_JITS: Dict[Any, Any] = {}
_ROW_SLICE_JITS: "OrderedDict[Any, Any]" = OrderedDict()
_ROW_SLICE_JITS_MAX = 1024
_IDX_FP8_WRITE_JITS_LOCK = threading.Lock()
_ZERO_LINEAR_BLK_CACHE: Dict[Tuple[Any, ...], bytes] = {}


def _mv(m: Any, k: Any, default: Any = None) -> Any:
    return m[k] if (m is not None and k in m) else default


def _slice_raw(a: Any, ix: Any) -> Any:
    return a[ix]


def _slice_bf16_u16(a: Any, ix: Any) -> Any:
    import jax
    from jax import numpy as jnp

    return jax.lax.bitcast_convert_type(a[ix], jnp.uint16)


def _slice_fp8_u8(a: Any, ix: Any) -> Any:
    import jax
    from jax import numpy as jnp

    return jax.lax.bitcast_convert_type(a[ix], jnp.uint8)


def _slice_cast_bf16_u16(a: Any, ix: Any) -> Any:
    import jax
    from jax import numpy as jnp

    return jax.lax.bitcast_convert_type(a[ix].astype(jnp.bfloat16), jnp.uint16)


_SLICE_KERNELS: Dict[str, Any] = {"raw": _slice_raw, "bf16_u16": _slice_bf16_u16, "fp8_u8": _slice_fp8_u8, "cast_bf16_u16": _slice_cast_bf16_u16}


def _slice_mode_for(arr_dt: str, cast_bf16: bool) -> Tuple[str, str]:
    mode = "bf16_u16" if arr_dt == "bfloat16" else ("fp8_u8" if arr_dt == "float8_e4m3fn" else ("cast_bf16_u16" if cast_bf16 else "raw"))
    out_dt = "uint16" if mode in ("bf16_u16", "cast_bf16_u16") else ("uint8" if mode == "fp8_u8" else arr_dt)
    return mode, out_dt


def _get_row_slice_jit(ck: Any, jax_mod: Any, mode: str, *, dev: Any = None, out_sharding: Any = None) -> Any:
    with _IDX_FP8_WRITE_JITS_LOCK:
        fn = _ROW_SLICE_JITS[ck] if ck in _ROW_SLICE_JITS else None
        if fn is not None:
            _ROW_SLICE_JITS.move_to_end(ck)
            return fn
        kernel = _SLICE_KERNELS[mode]
        tgt_sh = jax_mod.sharding.SingleDeviceSharding(dev) if dev is not None else out_sharding
        fn = jax_mod.jit(kernel, out_shardings=tgt_sh) if tgt_sh is not None else jax_mod.jit(kernel)
        _ROW_SLICE_JITS[ck] = fn
        while len(_ROW_SLICE_JITS) > _ROW_SLICE_JITS_MAX:
            _ROW_SLICE_JITS.popitem(last=False)
        return fn


def prewarm_row_slice_jits(arr_specs: Sequence[Tuple[Any, bool]], caps: Sequence[int] = (1, 2, 4, 8, 16, 32, 64)) -> int:
    """Precompile bucketed ``_ROW_SLICE_JITS`` shard/global slice kernels for ``kv_wire_read``."""
    np = _np()
    seen_arr, seen_loc, futs, jax = set(), set(), [], None
    for arr, cast_bf16 in arr_specs:
        if not pd_wire.is_jax_array(arr):
            continue
        if jax is None:
            import jax
        arr_dt, sh = str(arr.dtype), pd_wire.arr_sharding(arr)
        mode, _ = _slice_mode_for(arr_dt, bool(cast_bf16))
        ak = (tuple(int(d) for d in arr.shape), arr_dt, spmd_runner._sharding_key(sh), mode)
        if ak in seen_arr:
            continue
        seen_arr.add(ak)
        if spmd_mesh.is_fully_addressable(arr):
            dim0, repl_done = int(arr.shape[0]), False
            for sh_d in arr.addressable_shards:
                sl0 = sh_d.index[0]
                if type(sl0) is not slice or int(sh_d.data.shape[0]) <= 0:
                    continue
                is_repl = sl0.indices(dim0) == (0, dim0, 1) and all(sl == slice(None) for sl in sh_d.index[1:])
                if is_repl and repl_done:
                    continue
                if is_repl:
                    repl_done = True
                dev = spmd_mesh.ensure_local_device(jax, sh_d.device)
                sh_shape = tuple(int(d) for d in sh_d.data.shape)
                lk_base = (id(jax), sh_shape, arr_dt, dev, mode)
                if lk_base in seen_loc:
                    continue
                seen_loc.add(lk_base)
                max_cap = 1 << (sh_shape[0] - 1).bit_length()
                for cap in caps:
                    c_i = int(cap)
                    if c_i <= max_cap:
                        ck_loc = ("local_sh", id(jax), sh_shape, arr_dt, c_i, dev, mode)
                        fn_loc = _get_row_slice_jit(ck_loc, jax, mode, dev=dev)
                        futs.append(fn_loc(sh_d.data, jax.device_put(np.zeros((c_i,), dtype=np.int32), dev)))
        else:
            n_pg = int(arr.shape[0])
            for cap in caps:
                c_i = int(cap)
                if c_i <= n_pg:
                    ck = (id(jax), tuple(int(d) for d in arr.shape), arr_dt, spmd_runner._sharding_key(sh), mode, c_i)
                    fn = _get_row_slice_jit(ck, jax, mode, out_sharding=sh)
                    futs.append(fn(arr, spmd_mesh.put_replicated_for_array(jax, arr, np.zeros((c_i,), dtype=np.int32))))
    if futs:
        assert jax is not None
        jax.block_until_ready(futs)
    return len(futs)


def _snapshot_rows_device(arr: Any, idx_np: Any, *, cast_bf16: bool = False) -> Tuple[Any, str]:
    """Slice rows on device locally per shard (zero P() collective) into a non-donated buffer."""
    np = _np()
    if not pd_wire.is_jax_array(arr):
        return np.asarray(arr[idx_np]).copy(), str(arr.dtype)
    import jax

    arr_dt = str(arr.dtype)
    mode, out_dt = _slice_mode_for(arr_dt, cast_bf16)
    idx_1d = np.asarray(idx_np, dtype=np.int32).reshape(-1)
    if idx_1d.size == 0:
        return np.empty((0,) + tuple(int(d) for d in arr.shape[1:]), dtype=np.dtype(out_dt)), out_dt
    if spmd_mesh.is_fully_addressable(arr):
        idx_list, dim0, seen, pieces = [int(v) for v in idx_1d], int(arr.shape[0]), set(), []
        for sh_d in arr.addressable_shards:
            sl0 = sh_d.index[0]
            if type(sl0) is not slice:
                pieces = []
                break
            start, stop, step = sl0.indices(dim0)
            pos_list = [(out_i, (g - start) // step) for out_i, g in enumerate(idx_list) if start <= g < stop and (g - start) % step == 0]
            tail = sh_d.index[1:]
            tail_key = tuple((sl.start, sl.stop, sl.step) if type(sl) is slice else sl for sl in tail)
            s_key = (tail_key, tuple(p for p, _ in pos_list))
            if not pos_list or s_key in seen:
                continue
            seen.add(s_key)
            dev = spmd_mesh.ensure_local_device(jax, sh_d.device)
            b_loc, _ = pd_wire._bucket_idx_np(np.asarray([li for _, li in pos_list], dtype=np.int32))
            cap_loc = int(b_loc.size)
            ck_loc = ("local_sh", id(jax), tuple(int(d) for d in sh_d.data.shape), arr_dt, cap_loc, dev, mode)
            fn_loc = _get_row_slice_jit(ck_loc, jax, mode, dev=dev)
            sub_p = fn_loc(sh_d.data, jax.device_put(b_loc, dev))
            if "copy_to_host_async" in dir(sub_p):
                sub_p.copy_to_host_async()
            pieces.append(([p for p, _ in pos_list], tail, sub_p))
        if pieces:
            if len(pieces) == 1 and all(sl == slice(None) for sl in pieces[0][1]) and pieces[0][0] == list(range(len(idx_list))):
                p0 = pieces[0][2]
                return (p0 if int(p0.shape[0]) == len(idx_list) else ("slice", p0, len(idx_list))), out_dt
            return ("shards", len(idx_list), tuple(int(d) for d in arr.shape[1:]), pieces), out_dt

    sh = pd_wire.arr_sharding(arr)
    b_idx, n_valid = pd_wire._bucket_idx_np(idx_1d)
    cap = int(b_idx.size)
    idx_dev = spmd_mesh.put_replicated_for_array(jax, arr, b_idx)
    ck = (id(jax), tuple(int(d) for d in arr.shape), arr_dt, spmd_runner._sharding_key(sh), mode, cap)
    fn = _get_row_slice_jit(ck, jax, mode, out_sharding=sh)
    sub = fn(arr, idx_dev)
    if spmd_mesh.is_fully_addressable(sub) and "copy_to_host_async" in dir(sub):
        sub.copy_to_host_async()
    return (sub if cap == n_valid else ("slice", sub, n_valid)), out_dt


def _snapshot_to_host_np(sub: Any, out_dt: str) -> Any:
    np = _np()
    if type(sub) is np.ndarray:
        return np.asarray(sub, dtype=np.dtype(out_dt)) if str(sub.dtype) != out_dt else sub
    import jax

    if type(sub) is tuple and len(sub) == 3 and sub[0] == "slice":
        host = np.asarray(spmd_mesh.to_host_np(jax, sub[1]))[: int(sub[2])]
        return np.asarray(host, dtype=np.dtype(out_dt)) if str(host.dtype) != out_dt else host
    if type(sub) is tuple and len(sub) == 4 and sub[0] == "shards":
        _, n_out, tail_shape, pieces = sub
        out = np.empty((int(n_out),) + tuple(tail_shape), dtype=np.dtype(out_dt))
        for out_pos, tail_sl, piece_dev in pieces:
            p_np = np.asarray(jax.device_get(piece_dev))[: len(out_pos)]
            if str(p_np.dtype) != out_dt:
                p_np = np.asarray(p_np, dtype=np.dtype(out_dt))
            out[(np.asarray(out_pos, dtype=np.intp),) + tuple(tail_sl)] = p_np
        return out
    host = np.asarray(spmd_mesh.to_host_np(jax, sub))
    return np.asarray(host, dtype=np.dtype(out_dt)) if str(host.dtype) != out_dt else host


def _lock_ctx(obj: Any, attr: str) -> Any:
    if attr in dir(obj):
        lk = obj._staged_lock if attr == "_staged_lock" else obj._rs_pool_lock
        if lk is not None:
            return lk
    return nullcontext()


def read_rows(arr: Any, indices: Sequence[int]) -> Any:
    np = _np()
    raw = pd_wire.read_device_blocks(arr, np.asarray(indices, np.int32))
    if str(arr.dtype) == "bfloat16":
        import ml_dtypes

        dt = np.dtype(ml_dtypes.bfloat16)
    else:
        dt = np.dtype(str(arr.dtype))
    return np.frombuffer(raw, dtype=dt).reshape((len(indices),) + tuple(int(d) for d in arr.shape[1:])).copy()


def _touch_runner_slot(runner: Any, slot: Optional[int]) -> Optional[int]:
    if slot is not None and "_slot_book" in dir(runner) and runner._slot_book is not None:
        slot_lifecycle.touch_slot(runner._slot_book, int(slot), is_prefill=False)
    return slot


def put_rows(arr: Any, idx: Any, rows: Any) -> Any:
    np, rnp = _np(), _np().asarray(rows)
    if type(idx) is int:
        ix, r_arr = np.asarray([idx], np.int32), rnp[None, ...]
    else:
        ix, r_arr = np.asarray(idx, np.int32), rnp
    if str(arr.dtype) == "bfloat16":
        if str(r_arr.dtype) == "bfloat16":
            u16 = np.ascontiguousarray(r_arr).view(np.uint16)
        else:
            u16 = np.ascontiguousarray(bf16_wire.f32_to_bf16_u16(np.asarray(r_arr, np.float32)), np.uint16)
        raw = u16.tobytes()
    elif str(arr.dtype) == "float8_e4m3fn":
        if r_arr.dtype == np.uint8:
            raw = np.ascontiguousarray(r_arr, dtype=np.uint8).tobytes()
        else:
            import ml_dtypes

            raw = np.ascontiguousarray(r_arr, dtype=np.dtype(ml_dtypes.float8_e4m3fn)).view(np.uint8).tobytes()
    else:
        raw = np.ascontiguousarray(r_arr, dtype=np.dtype(str(arr.dtype))).tobytes()
    return pd_wire.write_device_blocks(arr, ix, raw, count=int(ix.size))


def staged_specs(cfg: Any) -> Tuple[Tuple[str, Optional[Tuple[int, ...]]], ...]:
    return (
        ("linear", cfg.gdn_layers),
        ("ple_conv_state", cfg.ple_layers),
        ("ple_ngram_ctx", None),
        ("indexer_state", cfg.full_attn_layers),
        ("indexer_rope_positions", cfg.full_attn_layers),
    )


def _cbt_candidates(cbt: Any, tag: str, row_idx: int, *, reverse: bool) -> List[int]:
    if type(cbt) is not dict:
        return []
    rows = _mv(cbt, tag)
    if type(rows) not in (list, tuple) or not (0 <= int(row_idx) < len(rows)):
        return []
    row = rows[int(row_idx)]
    if type(row) not in (list, tuple):
        return []
    non_neg = [int(b) for b in row if b is not None and int(b) >= 0]
    if not non_neg:
        return []
    pos = [b for b in non_neg if b > 0]
    ordered = list(reversed(pos)) if reverse else list(pos)
    allow_zero = (0 in non_neg) and (not pos or (row[0] is not None and int(row[0]) == 0))
    if allow_zero and 0 not in ordered:
        ordered.append(0)
    return list(dict.fromkeys(ordered))


def _staged_block_present(staged_tag: Any, blk: int, lyrs: Optional[Sequence[int]]) -> bool:
    if type(staged_tag) is not dict or not staged_tag:
        return False
    if lyrs is None:
        return int(blk) in staged_tag
    return any((int(blk), int(l)) in staged_tag for l in lyrs)


def resolve_staged_block(runner: Any, tag: str, lyrs: Optional[Sequence[int]], cbt: Any, row_idx: int, *, hint: Optional[int] = None) -> Optional[int]:
    staged = runner._staged if ("_staged" in dir(runner) and type(runner._staged) is dict) else None
    staged_tag = _mv(staged, tag)
    if not staged_tag:
        return None
    if hint is not None and _staged_block_present(staged_tag, int(hint), lyrs):
        return int(hint)
    return next((int(b) for b in _cbt_candidates(cbt, tag, row_idx, reverse=(tag != "linear")) if _staged_block_present(staged_tag, b, lyrs)), None)


def resolve_row_state_blocks(
    runner: Any, inputs: Mapping[str, Any], row_idx: int, raw_tails: Mapping[str, int], *, fresh: bool, is_decode: bool, rid_key: Optional[str],
) -> Tuple[Dict[str, int], bool]:
    cbt = _mv(inputs, INPUT_CACHE_BLOCK_TABLES)
    specs = staged_specs(runner.qwen38_config)
    tails_out: Dict[str, int] = dict(raw_tails)
    known_sl = _mv(runner._rec_rid_to_slot, rid_key) if rid_key is not None else None
    slot_blks = runner._slot_blks if "_slot_blks" in dir(runner) else {}
    bound_map = _mv(slot_blks, int(known_sl), {}) if known_sl is not None else {}
    blk_to_slot = runner._blk_to_slot if "_blk_to_slot" in dir(runner) else {}
    has_staged = False
    for tag, lyrs in specs:
        if not fresh:
            sb = resolve_staged_block(runner, tag, lyrs, cbt, row_idx, hint=_mv(tails_out, tag))
            if sb is not None:
                tails_out[tag] = sb
                has_staged = True
                continue
        cands = _cbt_candidates(cbt, tag, row_idx, reverse=(tag != "linear"))
        if not fresh:
            if (bb := _mv(bound_map, tag)) is not None and int(bb) in cands:
                tails_out[tag] = int(bb)
                continue
            if (cont_b := next((b for b in cands if (tag, int(b)) in blk_to_slot), None)) is not None:
                tails_out[tag] = int(cont_b)
                continue
        if tag == "linear" and is_decode and cands:
            tails_out[tag] = int(cands[0])
        elif tag == "linear" and _mv(tails_out, tag) is None and cands:
            tails_out[tag] = int(cands[0])
    return tails_out, has_staged


def row_staged_tags(
    runner: Any, inputs: Mapping[str, Any], row_idx: int, tails: Optional[Mapping[str, int]] = None,
) -> Set[str]:
    cbt = _mv(inputs, INPUT_CACHE_BLOCK_TABLES)
    return {
        tag
        for tag, lyrs in staged_specs(runner.qwen38_config)
        if resolve_staged_block(runner, tag, lyrs, cbt, row_idx, hint=_mv(tails, tag)) is not None
    }


def _blocks_overlap_rs(runner: Any, blocks: Sequence[int]) -> bool:
    rs = runner._decode_rs
    if rs is None or rs._stacked is None or rs._layout is None:
        return False
    bset = {int(b) for b in blocks}
    active = set(rs._layout.blocks)
    return any(b in active for b in bset)


def materialize_staged(
    runner: Any, sl: int, tails: Mapping[str, int], inputs: Mapping[str, Any], row_idx: int,
    *, preserve_unstaged: bool = False,
) -> bool:
    np, cfg, st = _np(), runner.qwen38_config, runner._store
    rec_rows: List[Any] = []
    rec_tgts: List[Tuple[Dict[Any, Any], Any]] = []
    conv_rows: List[Any] = []
    conv_tgts: List[Tuple[Dict[Any, Any], Any]] = []
    ple_rows: List[Any] = []
    ple_tgts: List[Tuple[Dict[Any, Any], Any]] = []
    ring_rows: List[Any] = []
    ring_tgts: List[Tuple[Dict[Any, Any], Any]] = []
    cbt, specs, consumed_tags, hist, rope_arr, touched = _mv(inputs, INPUT_CACHE_BLOCK_TABLES), staged_specs(cfg), [], None, None, False
    spec_map = {tag: lyrs for tag, lyrs in specs}
    with _lock_ctx(runner, "_staged_lock"):
        rs = runner._decode_rs
        direct_stacked = rs is not None and rs._stacked is not None and rs._layout is not None and sl in rs._layout.slot_map
        slot_coord: Tuple[int, ...] = rs._layout.slot_map[sl] if direct_stacked else (int(sl),)
        resolved: Dict[str, Optional[int]] = {}
        staged_unmatched: List[str] = []
        for tag, lyrs in specs:
            blk = resolve_staged_block(runner, tag, lyrs, cbt, row_idx, hint=_mv(tails, tag))
            resolved[tag] = blk
            if blk is None and type(cbt) is dict and tag in runner._staged and runner._staged[tag]:
                cands = _cbt_candidates(cbt, tag, row_idx, reverse=(tag != "linear"))
                if any(_staged_block_present(runner._staged[tag], b, lyrs) for b in cands):
                    staged_unmatched.append(tag)
        if staged_unmatched:
            _LOGGER.warning("qwen38 staged entries present for row=%d tags=%s but lookup missed; preserving staged", row_idx, staged_unmatched)
        if (bl := _mv(resolved, "linear")) is not None:
            lin_map = runner._staged["linear"]
            for l in cfg.gdn_layers:
                li = int(l)
                if (pr := _mv(lin_map, (bl, li))) is not None:
                    rec_rows.append(np.asarray(pr[0]))
                    conv_rows.append(np.asarray(pr[1]))
                    if direct_stacked:
                        rec_tgts.append((rs._stacked, ("gdn_recurrent", li)))
                        conv_tgts.append((rs._stacked, ("gdn_conv", li)))
                    else:
                        rec_tgts.append((st.gdn_recurrent, li))
                        conv_tgts.append((st.gdn_conv, li))
            if rec_rows:
                consumed_tags.append("linear")
        if (bk := _mv(resolved, "ple_conv_state")) is not None:
            ple_map = runner._staged["ple_conv_state"]
            for l in cfg.ple_layers:
                li = int(l)
                has_ple_tgt = (direct_stacked and ("ple_conv", li) in rs._stacked) or (not direct_stacked and st is not None and li in st.ple_conv)
                if (v := _mv(ple_map, (bk, li))) is not None and has_ple_tgt:
                    ple_rows.append(np.asarray(v))
                    ple_tgts.append((rs._stacked, ("ple_conv", li)) if direct_stacked else (st.ple_conv, li))
            if ple_rows:
                consumed_tags.append("ple_conv_state")
        if (bk := _mv(resolved, "indexer_state")) is not None:
            idx_map = runner._staged["indexer_state"]
            for l in cfg.full_attn_layers:
                li = int(l)
                has_ring_tgt = (direct_stacked and ("ring", li) in rs._stacked) or (not direct_stacked and st is not None and li in st.ring)
                if (v := _mv(idx_map, (bk, li))) is not None and has_ring_tgt:
                    ring_rows.append(np.asarray(v))
                    ring_tgts.append((rs._stacked, ("ring", li)) if direct_stacked else (st.ring, li))
            if ring_rows:
                consumed_tags.append("indexer_state")
        if (bc := _mv(resolved, "ple_ngram_ctx")) is not None and (raw_hist := _mv(runner._staged["ple_ngram_ctx"], bc)) is not None:
            hist = list(raw_hist)
            consumed_tags.append("ple_ngram_ctx")
        if (br := _mv(resolved, "indexer_rope_positions")) is not None:
            rp_map = runner._staged["indexer_rope_positions"]
            for l in cfg.full_attn_layers:
                rv = _mv(rp_map, (br, int(l)))
                if rv is not None:
                    rope_arr = rv
                    consumed_tags.append("indexer_rope_positions")
                    break
        group_entries: List[Tuple[Any, Sequence[Tuple[Dict[Any, Any], Any]]]] = []
        for r_list, t_list in ((rec_rows, rec_tgts), (conv_rows, conv_tgts), (ple_rows, ple_tgts), (ring_rows, ring_tgts)):
            if r_list:
                group_entries.append((np.stack(r_list, axis=0), t_list))
        if group_entries:
            jax_mod = runner._decode_rs._jax if runner._decode_rs is not None else None
            with (_lock_ctx(runner, "_rs_pool_lock") if direct_stacked else nullcontext()):
                pool_sharding.batch_scatter_staged_groups(jax_mod, group_entries, slot_coord)
            touched = True
        if hist is not None:
            runner._ple_history[sl] = hist
            touched = True
        if rope_arr is not None:
            touched = True
            if st is not None and 0 <= sl < st.state_slots:
                rnp = np.asarray(rope_arr, np.int32)
                if rnp.ndim == 2 and rnp.shape[0] >= 1 and rnp.shape[1] >= 3:
                    st.open_blk_pos0[sl] = rnp[0, :3]
                has_magic = rnp.ndim == 2 and rnp.shape[0] >= 2 and rnp.shape[1] >= 3 and int(rnp[1, 2]) == _MROPE_TAG_MAGIC
                st.mrope_delta[sl] = np.int32(int(rnp[1, 0])) if has_magic else np.int32(0)
                st.has_mrope_delta[sl] = bool(int(rnp[1, 1])) if has_magic else False
        elif touched and not (preserve_unstaged or ("_preserve_unstaged_slots" in dir(runner) and int(sl) in runner._preserve_unstaged_slots)):
            if st is not None and 0 <= sl < st.state_slots:
                c = max(1, int(cfg.indexer_compress_ratio))
                slens = _mv(inputs, INPUT_SEQ_LENS, ())
                prev = int(slens[row_idx]) if 0 <= row_idx < len(slens) else 0
                st.open_blk_pos0[sl] = (prev // c) * c
                st.mrope_delta[sl] = np.int32(0)
                st.has_mrope_delta[sl] = False
        for tag in consumed_tags:
            lyrs = _mv(spec_map, tag)
            to_pop: List[int] = []
            if (r_blk := _mv(resolved, tag)) is not None:
                to_pop.append(int(r_blk))
            if type(cbt) is dict and type(rows := _mv(cbt, tag)) in (list, tuple) and 0 <= int(row_idx) < len(rows):
                to_pop.extend(int(b) for b in rows[int(row_idx)] if b is not None and int(b) >= 0)
            for b in dict.fromkeys(to_pop):
                for key in ((b,) if lyrs is None else ((b, int(l)) for l in lyrs)):
                    runner._staged[tag].pop(key, None)
    return touched


def parse_native_tag(tag: Optional[str]) -> Optional[pd_wire.WireTag]:
    if tag is None or tag.strip().split("@", 1)[0] not in _NATIVE_TAGS:
        return None
    return pd_wire.parse_wire_tag(tag, _NATIVE_TAGS, aliases={TAG_GDN_STATE: "linear"}, label="qwen38")


def opaque_spec(cfg: Any, base: str) -> Tuple[Tuple[int, ...], Tuple[int, ...], str]:
    return {
        "ple_conv_state": (cfg.ple_layers, (cfg.ple_conv_state_len, cfg.hc_dim), "bfloat16"),
        "ple_ngram_ctx": (cfg.ple_layers, (cfg.ngram_size - 1,), "int64"),
        "indexer_state": (cfg.full_attn_layers, (2 * cfg.indexer_compress_ratio, cfg.indexer_head_dim), "float32"),
        "indexer_rope_positions": (cfg.full_attn_layers, (2 * cfg.indexer_compress_ratio, 3), "int32"),
    }[base]


def draft_wire_target(runner: Any, base: str, blocks: List[int], layers: Optional[List[int]]) -> Tuple[Any, List[int]]:
    face = runner._mtp_face()
    pd_wire.validate_layer_indices(layers, (0,), base)
    nb = pd_wire.validate_linear_blocks(blocks, unique=True) if base == "draft_indexer_state" else pd_wire.validate_block_ids(blocks, face.num_pages)
    return face, nb


def kv_wire_read(runner: Any, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
    if (wt := parse_native_tag(tag)) is None:
        return runner._pd_kv_wire_adapter().kv_read(blocks, layers, tag=tag)
    np, cfg, base = _np(), runner.qwen38_config, wt.base
    if base in _DRAFT_TAGS:
        face, nb_d = draft_wire_target(runner, base, blocks, layers)
        return face.kv_read_draft(nb_d, base, tp_rank=wt.tp_rank, tp_size=wt.tp_size)
    st, pl = runner._store, runner.pools
    if base == "indexer_kv":
        nb = pd_wire.validate_block_ids(blocks, pl.kv_num_blocks)
        nl = pd_wire.validate_layer_indices(layers, cfg.full_attn_layers, base)
        idx_np = np.asarray(nb, np.int32)
        snapshots_idx: List[Tuple[Any, str]] = []
        for idx_i, l in enumerate(nl):
            li = int(l)
            with pd_wire.get_layer_io_lock(TAG_INDEXER_K, li):
                with _lock_ctx(runner, "_rs_pool_lock"):
                    runner._sync_store_to_pools(sync_stacked=(idx_i == 0), tag=TAG_INDEXER_K, layers=[li])
                    arr_i = st.indexer[li] if st is not None else pl.indexer(li)
                    snapshots_idx.append(_snapshot_rows_device(arr_i, idx_np, cast_bf16=True))
        return b"".join(pd_wire.pack_opaque_blocks(_snapshot_to_host_np(sub, out_dt), dtype="bfloat16") for sub, out_dt in snapshots_idx)
    nb = pd_wire.validate_linear_blocks(blocks, unique=True)
    if base == "linear":
        nl = pd_wire.validate_layer_indices(layers, cfg.gdn_layers, base)
        sdt = str((runner.config["ssm_state_dtype"] if "ssm_state_dtype" in runner.config else None) or "float32")
        cdt = str((runner.config["conv_state_dtype"] if "conv_state_dtype" in runner.config else None) or "bfloat16")
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv, km1 = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim - 1
        z_key = (nv, dk, dv, int(cfg.gdn_conv_dim), km1, nk, int(wt.tp_rank), int(wt.tp_size), sdt, cdt)
        with _IDX_FP8_WRITE_JITS_LOCK:
            zero_blk = _ZERO_LINEAR_BLK_CACHE[z_key] if z_key in _ZERO_LINEAR_BLK_CACHE else None
            if zero_blk is None:
                z_sw, z_cw = np.zeros((nv, dv, dk), np.float32), np.zeros((km1, int(cfg.gdn_conv_dim)), np.float32)
                if wt.tp_size > 1:
                    z_sw, z_cw = pd_wire.slice_linear_tp_shard(z_sw, z_cw, wt.tp_rank, wt.tp_size, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv)
                zero_blk = pd_wire.pack_linear_block(z_sw, z_cw, ssm_dtype=sdt, conv_dtype=cdt)
                if len(_ZERO_LINEAR_BLK_CACHE) < 64:
                    _ZERO_LINEAR_BLK_CACHE[z_key] = zero_blk
        staged_hits: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
        dev_snaps: Dict[int, Tuple[List[int], Tuple[Any, str], Tuple[Any, str]]] = {}
        with _lock_ctx(runner, "_staged_lock"):
            with _lock_ctx(runner, "_rs_pool_lock"):
                runner._sync_store_to_pools(tag=base)
                slots_by_idx = [_touch_runner_slot(runner, runner._blk_to_slot[("linear", b)] if ("linear", b) in runner._blk_to_slot else None) for b in nb]
                staged_lin = runner._staged["linear"]
                for l in nl:
                    need_i: List[int] = []
                    need_sl: List[int] = []
                    for bi, b in enumerate(nb):
                        if (b, l) in staged_lin:
                            staged_hits[(bi, l)] = staged_lin[(b, l)]
                        elif slots_by_idx[bi] is not None:
                            need_i.append(bi)
                            need_sl.append(int(slots_by_idx[bi]))
                    if need_sl:
                        rec_a, conv_a = (st.gdn_recurrent[l], st.gdn_conv[l]) if st is not None else (pl.recurrent(l), pl.conv(l))
                        need_np = np.asarray(need_sl, np.int32)
                        dev_snaps[l] = (
                            need_i,
                            _snapshot_rows_device(rec_a, need_np, cast_bf16=(sdt == "bfloat16")),
                            _snapshot_rows_device(conv_a, need_np, cast_bf16=(cdt == "bfloat16")),
                        )
        parts: List[bytes] = []
        fast_tp1 = wt.tp_size <= 1
        for l in nl:
            fetched: Dict[int, Tuple[Any, Any]] = {}
            if l in dev_snaps:
                need_i, rec_s, conv_s = dev_snaps[l]
                r_batch = _snapshot_to_host_np(rec_s[0], rec_s[1])
                c_batch = _snapshot_to_host_np(conv_s[0], conv_s[1])
                for k_i, bi in enumerate(need_i):
                    fetched[bi] = (r_batch[k_i], c_batch[k_i])
            for bi in range(len(nb)):
                if (bi, l) in staged_hits:
                    ssm, conv = staged_hits[(bi, l)]
                elif bi in fetched:
                    ssm, conv = fetched[bi]
                else:
                    parts.append(zero_blk)
                    continue
                if fast_tp1:
                    sw, cw = ssm.swapaxes(-1, -2), conv.T
                else:
                    sw, cw = pd_wire.slice_linear_tp_shard(
                        np.ascontiguousarray(ssm.swapaxes(-1, -2)), np.ascontiguousarray(conv.T), wt.tp_rank, wt.tp_size,
                        num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
                    )
                parts.append(pd_wire.pack_linear_block(sw, cw, ssm_dtype=sdt, conv_dtype=cdt))
        return b"".join(parts)
    known_l, esh, edt = opaque_spec(cfg, base)
    nl = pd_wire.validate_layer_indices(layers, known_l, base)
    if base == "ple_ngram_ctx":
        keep, eos = cfg.ngram_size - 1, int(cfg.eos_token_id)
        hist_srcs: List[Optional[Sequence[int]]] = []
        with _lock_ctx(runner, "_staged_lock"):
            with _lock_ctx(runner, "_rs_pool_lock"):
                runner._sync_store_to_pools(tag=base)
                for b in nb:
                    if b in runner._staged[base]:
                        src = runner._staged[base][b]
                    elif (sl := _touch_runner_slot(runner, runner._blk_to_slot[(base, b)] if (base, b) in runner._blk_to_slot else None)) is not None:
                        src = runner._ple_history[sl] if sl in runner._ple_history else None
                    else:
                        src = None
                    hist_srcs.append(list(src[-keep:]) if src else [])
        rows = [np.asarray([eos] * (keep - len(h)) + h, np.int64) for h in hist_srcs]
        return pd_wire.pack_opaque_blocks(rows, dtype=edt) * len(nl)
    if base == "ple_conv_state":
        ple_staged: Dict[Tuple[int, int], Any] = {}
        ple_snaps: Dict[int, Tuple[List[int], Tuple[Any, str]]] = {}
        with _lock_ctx(runner, "_staged_lock"):
            with _lock_ctx(runner, "_rs_pool_lock"):
                runner._sync_store_to_pools(tag=base)
                slots_by_idx = [_touch_runner_slot(runner, runner._blk_to_slot[(base, b)] if (base, b) in runner._blk_to_slot else None) for b in nb]
                for l in nl:
                    need_i_p: List[int] = []
                    need_sl_p: List[int] = []
                    for bi, b in enumerate(nb):
                        if (b, l) in runner._staged[base]:
                            ple_staged[(bi, l)] = runner._staged[base][(b, l)]
                        elif slots_by_idx[bi] is not None:
                            need_i_p.append(bi)
                            need_sl_p.append(int(slots_by_idx[bi]))
                    if need_sl_p:
                        arr_p = st.ple_conv[l] if st is not None else pl.ple_conv(l)
                        ple_snaps[l] = (need_i_p, _snapshot_rows_device(arr_p, np.asarray(need_sl_p, np.int32), cast_bf16=(edt == "bfloat16")))
        out_p: List[bytes] = []
        zero_ple = np.zeros((cfg.ple_conv_state_len, cfg.hc_dim), np.float32)
        for l in nl:
            fetched_p: Dict[int, Any] = {}
            if l in ple_snaps:
                need_i_p, p_snap = ple_snaps[l]
                p_batch = _snapshot_to_host_np(p_snap[0], p_snap[1])
                for k_i, bi in enumerate(need_i_p):
                    fetched_p[bi] = p_batch[k_i]
            rows_l = []
            for bi in range(len(nb)):
                if (bi, l) in ple_staged:
                    rows_l.append(np.ascontiguousarray(ple_staged[(bi, l)].T))
                elif bi in fetched_p:
                    rows_l.append(fetched_p[bi].T)
                else:
                    rows_l.append(zero_ple)
            out_p.append(pd_wire.pack_opaque_blocks(rows_l, dtype=edt))
        return b"".join(out_p)
    if base == "indexer_rope_positions":
        rp_rows_by_layer: List[List[Any]] = []
        with _lock_ctx(runner, "_staged_lock"):
            with _lock_ctx(runner, "_rs_pool_lock"):
                runner._sync_store_to_pools(tag=base)
                for l in nl:
                    rows_rp = []
                    for b in nb:
                        if (srp := (runner._staged[base][(b, l)] if (b, l) in runner._staged[base] else None)) is not None:
                            rows_rp.append(np.ascontiguousarray(srp, np.int32))
                        else:
                            arr_rp = np.zeros(esh, np.int32)
                            sl = _touch_runner_slot(runner, next((runner._blk_to_slot[(tk, b)] for tk in (base, "indexer_state", "linear") if (tk, b) in runner._blk_to_slot and runner._blk_to_slot[(tk, b)] is not None), None))
                            if sl is not None and st is not None and 0 <= sl < st.state_slots:
                                arr_rp[0] = st.open_blk_pos0[sl]
                                if int(arr_rp.shape[0]) >= 2:
                                    arr_rp[1, 0] = int(st.mrope_delta[sl])
                                    arr_rp[1, 1] = int(bool(st.has_mrope_delta[sl]))
                                    arr_rp[1, 2] = _MROPE_TAG_MAGIC
                            rows_rp.append(arr_rp)
                    rp_rows_by_layer.append(rows_rp)
        return b"".join(pd_wire.pack_opaque_blocks(rows_rp, dtype=edt) for rows_rp in rp_rows_by_layer)
    idx_staged: Dict[Tuple[int, int], Any] = {}
    idx_snaps: Dict[int, Tuple[List[int], Tuple[Any, str]]] = {}
    with _lock_ctx(runner, "_staged_lock"):
        with _lock_ctx(runner, "_rs_pool_lock"):
            runner._sync_store_to_pools(tag=base)
            slots_by_idx = [_touch_runner_slot(runner, runner._blk_to_slot[(base, b)] if (base, b) in runner._blk_to_slot else None) for b in nb]
            for l in nl:
                need_i_r: List[int] = []
                need_sl_r: List[int] = []
                for bi, b in enumerate(nb):
                    if (rg := (runner._staged[base][(b, l)] if (b, l) in runner._staged[base] else None)) is not None:
                        idx_staged[(bi, l)] = np.array(rg, copy=True)
                    elif st is not None and l in st.ring and slots_by_idx[bi] is not None:
                        need_i_r.append(bi)
                        need_sl_r.append(int(slots_by_idx[bi]))
                if need_sl_r:
                    idx_snaps[l] = (need_i_r, _snapshot_rows_device(st.ring[l], np.asarray(need_sl_r, np.int32)))
    c = cfg.indexer_compress_ratio
    out_r: List[bytes] = []
    for l in nl:
        arr_i = np.zeros((len(nb),) + esh, np.float32)
        if l in idx_snaps:
            need_i_r, r_snap = idx_snaps[l]
            r_batch = _snapshot_to_host_np(r_snap[0], r_snap[1])
            for k_i, bi in enumerate(need_i_r):
                arr_i[bi, :c] = r_batch[k_i]
        for bi in range(len(nb)):
            if (bi, l) in idx_staged:
                arr_i[bi, :c] = idx_staged[(bi, l)][:c]
        out_r.append(pd_wire.pack_opaque_blocks(arr_i, dtype=edt))
    return b"".join(out_r)


def _write_indexer_on_device(
    jax: Any, jnp: Any, pools: Any, lyr: int, idx_np: Any, unp: Any, *, has_fp8: bool, idx_cache: Dict[Any, Any],
    commit_lock: Any = None, pre_commit: Any = None, post_commit: Any = None,
) -> None:
    np = _np()
    idx_a = pools.indexer(lyr)
    lk = nullcontext() if commit_lock is None else commit_lock
    if not has_fp8 or not pd_wire.is_jax_array(idx_a):
        qf_u8 = qs_u8 = None
        if has_fp8:
            qf, qs = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, jax.lax, jnp.asarray(unp.astype(np.float32), jnp.float32))
            qf_u8 = np.asarray(jax.lax.bitcast_convert_type(qf, jnp.uint8), dtype=np.uint8)
            qs_u8 = np.asarray(qs, dtype=np.uint8)
        with lk:
            if pre_commit is not None:
                pre_commit()
            pools.replace_indexer(lyr, put_rows(pools.indexer(lyr), idx_np, unp.astype(np.float32)))
            if has_fp8:
                pools.replace_indexer_fp8(lyr, put_rows(pools.indexer_fp8(lyr), idx_np, qf_u8))
                pools.replace_indexer_scale(lyr, put_rows(pools.indexer_scale(lyr), idx_np, qs_u8))
            if post_commit is not None:
                post_commit()
        return
    fp8_a, scl_a = pools.indexer_fp8(lyr), pools.indexer_scale(lyr)
    sh_i, sh_f, sh_s = pd_wire.arr_sharding(idx_a), pd_wire.arr_sharding(fp8_a), pd_wire.arr_sharding(scl_a)
    ix_dev = idx_cache[sh_i] if sh_i in idx_cache else None
    if ix_dev is None:
        ix_dev = spmd_mesh.put_replicated_for_array(jax, idx_a, idx_np)
        idx_cache[sh_i] = ix_dev
    is_bf16 = str(unp.dtype) == "bfloat16"
    val_host = np.ascontiguousarray(unp).view(np.uint16) if is_bf16 else np.ascontiguousarray(unp, dtype=np.float32)
    val_dev = spmd_mesh.put_replicated_for_array(jax, idx_a, val_host)
    ck = (id(jax), is_bf16, tuple(int(d) for d in idx_a.shape), str(idx_a.dtype), sh_i, sh_f, sh_s)
    with _IDX_FP8_WRITE_JITS_LOCK:
        fn = _IDX_FP8_WRITE_JITS[ck] if ck in _IDX_FP8_WRITE_JITS else None
        if fn is None:
            def _body(ia: Any, fa: Any, sa: Any, ix: Any, raw_v: Any) -> Tuple[Any, Any, Any]:
                v = jax.lax.bitcast_convert_type(raw_v, jnp.bfloat16) if is_bf16 else raw_v
                qf, qs = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, jax.lax, v)
                return ia.at[ix].set(v.astype(ia.dtype)), fa.at[ix].set(qf.astype(fa.dtype)), sa.at[ix].set(qs.astype(sa.dtype))

            kw: Dict[str, Any] = {"donate_argnums": (0, 1, 2)}
            if sh_i is not None and sh_f is not None and sh_s is not None:
                kw["out_shardings"] = (sh_i, sh_f, sh_s)
            fn = jax.jit(_body, **kw)
            if len(_IDX_FP8_WRITE_JITS) < 64:
                _IDX_FP8_WRITE_JITS[ck] = fn
    with lk:
        if pre_commit is not None:
            pre_commit()
        n_i, n_f, n_s = fn(pools.indexer(lyr), pools.indexer_fp8(lyr), pools.indexer_scale(lyr), ix_dev, val_dev)
        pools.replace_indexer(lyr, n_i)
        pools.replace_indexer_fp8(lyr, n_f)
        pools.replace_indexer_scale(lyr, n_s)
        if post_commit is not None:
            post_commit()


def _blocks_overlap_rs(runner: Any, blocks: Sequence[int]) -> bool:
    rs = runner._decode_rs
    if rs is None or rs._stacked is None or rs._layout is None:
        return False
    bset = {int(b) for b in blocks}
    active = set(rs._layout.blocks)
    return bool(bset & active)


def kv_wire_write(runner: Any, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
    if (wt := parse_native_tag(tag)) is None:
        return runner._pd_kv_wire_adapter().kv_write(blocks, layers, payload, tag=tag)
    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    np, cfg, base, mv = _np(), runner.qwen38_config, wt.base, memoryview(payload)
    if base in _DRAFT_TAGS:
        face, nb_d = draft_wire_target(runner, base, blocks, layers)
        return face.kv_write_draft(nb_d, bytes(mv), base, tp_rank=wt.tp_rank, tp_size=wt.tp_size)
    if base == "indexer_kv":
        nb = pd_wire.validate_block_ids(blocks, runner.pools.kv_num_blocks)
        nl = pd_wire.validate_layer_indices(layers, cfg.full_attn_layers, base)
        if len(mv) % len(nl):
            raise ValueError(f"indexer_kv payload size {len(mv)} not divisible by {len(nl)} layers")
        lseg, pb, di = len(mv) // len(nl), int(runner.kv_page_tokens) // cfg.indexer_compress_ratio, cfg.indexer_head_dim
        has_fp8 = "indexer_fp8" in dir(runner.pools) and "indexer_scale" in dir(runner.pools)
        import jax
        import jax.numpy as jnp
        idx_np, idx_cache = np.asarray(nb, np.int32), {}
        for i, l in enumerate(nl):
            li = int(l)
            unp = pd_wire.unpack_opaque_blocks(mv[i * lseg : (i + 1) * lseg], count=len(nb), elem_shape=(pb, di), dtype="bfloat16")
            with pd_wire.get_layer_io_lock(TAG_INDEXER_K, li):
                def _pre(lyr_i: int = li) -> None:
                    overlap = _blocks_overlap_rs(runner, nb)
                    runner._sync_store_to_pools(disengage_rs=overlap, sync_stacked=overlap, tag=TAG_INDEXER_K, layers=[lyr_i])

                def _post(lyr_i: int = li) -> None:
                    runner._sync_pools_to_store(nb, tag=TAG_INDEXER_K, layers=[lyr_i])

                _write_indexer_on_device(
                    jax, jnp, runner.pools, li, idx_np, unp, has_fp8=has_fp8, idx_cache=idx_cache,
                    commit_lock=_lock_ctx(runner, "_rs_pool_lock"), pre_commit=_pre, post_commit=_post,
                )
        return len(mv)
    nb = pd_wire.validate_linear_blocks(blocks, unique=True)
    if base == "linear":
        nl = pd_wire.validate_layer_indices(layers, cfg.gdn_layers, base)
        sdt = str((runner.config["ssm_state_dtype"] if "ssm_state_dtype" in runner.config else None) or "float32")
        cdt = str((runner.config["conv_state_dtype"] if "conv_state_dtype" in runner.config else None) or "bfloat16")
        tb = len(nl) * len(nb)
        if len(mv) % tb:
            raise ValueError(f"linear payload size {len(mv)} not divisible by {tb}")
        bb = len(mv) // tb
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv, km1 = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim - 1
        lk, lv = nk // wt.tp_size, nv // wt.tp_size
        qkv_l = 2 * lk * dk + lv * dv
        eff_sdt, pos = pd_wire.resolve_linear_ssm_dtype(bb, lv * dv * dk, km1 * qkv_l * kv_pools.dtype_itemsize(cdt), ssm_dtype=sdt), 0
        with _lock_ctx(runner, "_staged_lock"):
            for l in nl:
                for b in nb:
                    sw, cw = pd_wire.unpack_linear_block(mv[pos : pos + bb], ssm_shape=(lv, dv, dk), conv_shape=(km1, qkv_l), ssm_dtype=eff_sdt, conv_dtype=cdt)
                    pos += bb
                    sr = np.ascontiguousarray(sw.astype(np.float32).swapaxes(-1, -2))
                    cr = np.ascontiguousarray(cw.astype(np.float32).T)
                    if wt.tp_size > 1:
                        cs, cc = runner._staged["linear"][(b, l)] if (b, l) in runner._staged["linear"] else (np.zeros((nv, dk, dv), np.float32), np.zeros((cfg.gdn_conv_dim, km1), np.float32))
                        sr, cr = pd_wire.reassemble_linear_tp_shard(
                            cs, cc, sr, cr, wt.tp_rank, wt.tp_size, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv, conv_channel_first=True,
                        )
                    runner._staged["linear"][(b, l)] = (sr, cr)
        return len(mv)
    known_l, esh, edt = opaque_spec(cfg, base)
    nl = pd_wire.validate_layer_indices(layers, known_l, base)
    if len(mv) % len(nl):
        raise ValueError(f"{base} payload size {len(mv)} not divisible by {len(nl)} layers")
    lseg = len(mv) // len(nl)
    with _lock_ctx(runner, "_staged_lock"):
        for i, l in enumerate(nl):
            vals = pd_wire.unpack_opaque_blocks(mv[i * lseg : (i + 1) * lseg], count=len(nb), elem_shape=esh, dtype=edt)
            if base == "ple_ngram_ctx":
                for j, b in enumerate(nb):
                    runner._staged[base][b] = [int(x) for x in vals[j].tolist()]
                break
            for j, b in enumerate(nb):
                if base == "ple_conv_state":
                    runner._staged[base][(b, l)] = np.ascontiguousarray(vals[j].astype(np.float32).T)
                elif base == "indexer_rope_positions":
                    runner._staged[base][(b, l)] = np.ascontiguousarray(vals[j], np.int32)
                else:
                    runner._staged[base][(b, l)] = np.ascontiguousarray(vals[j, : cfg.indexer_compress_ratio], np.float32)
    return len(mv)


class _SafeLayerReadyGroup(kv_pools.LayerReadyGroup):
    def __init__(self, arrays: Sequence[Any], lock_key: Any, layer: int, refresh: Any, *, lock: Any = None) -> None:
        super().__init__(arrays)
        self._lock_key, self._layer, self._refresh, self._lock = lock_key, int(layer), refresh, lock

    def block_until_ready(self) -> None:
        np = _np()
        for arr in list(self.arrays):
            if type(arr) is np.ndarray:
                continue
            try:
                arr.block_until_ready()
            except RuntimeError as exc:
                if "deleted" not in str(exc).lower():
                    raise
                if self._lock is not None:
                    with self._lock:
                        cur_arrs = [a for a in self._refresh(self._layer) if a is not None]
                        for cur in cur_arrs:
                            if type(cur) is not np.ndarray:
                                cur.block_until_ready()
                    return
                with pd_wire.get_layer_io_lock(self._lock_key, self._layer):
                    cur_arrs = [a for a in self._refresh(self._layer) if a is not None]
                for cur in cur_arrs:
                    if type(cur) is not np.ndarray:
                        cur.block_until_ready()
                return


def _pick_indexer_arrays(st: Any, pl: Any, li: int, base: str) -> Tuple[Any, ...]:
    has_fp8_st = st is not None and "indexer_fp8" in dir(st) and "indexer_scale" in dir(st)
    has_fp8_pl = pl is not None and "indexer_fp8" in dir(pl) and "indexer_scale" in dir(pl)
    if st is not None:
        if base == "indexer_kv" and has_fp8_st:
            return (_mv(st.indexer, li), _mv(st.indexer_fp8, li), _mv(st.indexer_scale, li), _mv(st.ring, li))
        return (_mv(st.indexer, li), _mv(st.ring, li))
    if pl is not None:
        if base == "indexer_kv" and has_fp8_pl:
            return (pl.indexer(li), pl.indexer_fp8(li), pl.indexer_scale(li))
        return (pl.indexer(li),)
    return ()


def _collect_desc_arrays(desc: Any, st: Any, li: int) -> List[Any]:
    arrs = list(desc.get_arrays(li))
    if st is not None:
        if desc.tag == TAG_QSA_KV:
            extras: Tuple[Any, ...] = (_mv(st.qsa_k, li), _mv(st.qsa_v, li))
        elif "indexer_fp8" in dir(st) and "indexer_scale" in dir(st):
            extras = (_mv(st.indexer, li), _mv(st.indexer_fp8, li), _mv(st.indexer_scale, li))
        else:
            extras = (_mv(st.indexer, li),)
        arrs.extend(ex for ex in extras if ex is not None and not any(ex is a for a in arrs))
    return arrs


def _native_layer_ids(cfg: Any, base: str) -> Tuple[int, ...]:
    if base == "linear":
        return tuple(int(l) for l in cfg.gdn_layers)
    if base in ("ple_conv_state", "ple_ngram_ctx"):
        return tuple(int(l) for l in cfg.ple_layers)
    return tuple(int(l) for l in cfg.full_attn_layers)


def _pick_native_arrays(st: Any, pl: Any, li: int, base: str) -> List[Any]:
    if base == "linear":
        raw: Tuple[Any, ...] = (_mv(st.gdn_recurrent, li), _mv(st.gdn_conv, li)) if st is not None else ((pl.recurrent(li), pl.conv(li)) if pl is not None else ())
    elif base in ("ple_conv_state", "ple_ngram_ctx"):
        raw = (_mv(st.ple_conv, li),) if st is not None else ((pl.ple_conv(li),) if pl is not None else ())
    else:
        raw = _pick_indexer_arrays(st, pl, li, base)
    return [a for a in raw if a is not None]


def kv_wire_layers(runner: Any, tag: Optional[str]) -> Dict[int, kv_pools.LayerReadyGroup]:
    if (wt := parse_native_tag(tag)) is not None:
        cfg, st, pl, base = runner.qwen38_config, runner._store, runner.pools, wt.base
        if base in _DRAFT_TAGS:
            face = runner._mtp_device_obj
            if face is None:
                return {0: kv_pools.LayerReadyGroup([])}
            with face._pool_lock:
                return {0: _SafeLayerReadyGroup(list(face._pools), TAG_DRAFT_KV, 0, lambda _li, _f=face: list(_f._pools), lock=face._pool_lock)}
        rs_lock, out_n = _lock_ctx(runner, "_rs_pool_lock"), {}
        is_idx = base not in ("linear", "ple_conv_state", "ple_ngram_ctx")
        pick_n, ltag = (lambda x: _pick_native_arrays(st, pl, x, base)), (TAG_INDEXER_K if is_idx else base)
        for li in _native_layer_ids(cfg, base):
            if is_idx:
                with pd_wire.get_layer_io_lock(TAG_INDEXER_K, li), rs_lock:
                    out_n[li] = _SafeLayerReadyGroup(pick_n(li), ltag, li, pick_n, lock=rs_lock)
            else:
                with rs_lock:
                    out_n[li] = _SafeLayerReadyGroup(pick_n(li), ltag, li, pick_n, lock=rs_lock)
        return out_n
    desc, _ = runner._pd_kv_wire_adapter().parse(tag)
    st, rs_lock, out = runner._store, _lock_ctx(runner, "_rs_pool_lock"), {}
    for li in (int(l) for l in desc.known_layers()):
        with pd_wire.get_layer_io_lock(desc.tag, li), rs_lock:
            out[li] = _SafeLayerReadyGroup(_collect_desc_arrays(desc, st, li), desc.tag, li, lambda x: _collect_desc_arrays(desc, st, x), lock=rs_lock)
    return out


def kv_wait_ready(runner: Any, layers: Optional[List[int]] = None, tag: Optional[str] = None) -> None:
    if (wt := parse_native_tag(tag)) is not None:
        cfg, st, pl, base = runner.qwen38_config, runner._store, runner.pools, wt.base
        if base in _DRAFT_TAGS:
            face = runner._mtp_device_obj
            if face is not None:
                with face._pool_lock:
                    kv_pools.LayerReadyGroup(list(face._pools)).block_until_ready()
            return
        nl = pd_wire.validate_layer_indices(layers, _native_layer_ids(cfg, base), base)
        with _lock_ctx(runner, "_rs_pool_lock"):
            for li in nl:
                kv_pools.LayerReadyGroup(_pick_native_arrays(st, pl, int(li), base)).block_until_ready()
        return
    if runner.pools is None:
        return
    desc, _ = runner._pd_kv_wire_adapter().parse(tag)
    nl, st = pd_wire.validate_layer_indices(layers, desc.known_layers(), desc.tag), runner._store
    with _lock_ctx(runner, "_rs_pool_lock"):
        for li in nl:
            kv_pools.LayerReadyGroup(_collect_desc_arrays(desc, st, int(li))).block_until_ready()


__all__ = [
    "_DRAFT_TAGS", "_MROPE_TAG_MAGIC", "_NATIVE_TAGS", "_STATE_TAGS", "draft_wire_target",
    "kv_wait_ready", "kv_wire_layers", "kv_wire_read", "kv_wire_write", "materialize_staged", "opaque_spec",
    "parse_native_tag", "prewarm_row_slice_jits", "put_rows", "read_rows", "resolve_row_state_blocks",
    "resolve_staged_block", "row_staged_tags", "staged_specs",
]
