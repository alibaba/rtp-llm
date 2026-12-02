# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next native PD KV wire serialization, staging, and opaque tag helpers."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import INPUT_CACHE_BLOCK_TABLES
from rtp_llm.tpu.worker.runtime import bf16_wire, kv_pools, pd_wire

from .batch_types import _np
from .config import TAG_GDN_STATE, TAG_INDEXER_K, TAG_QSA_KV
from .mtp_exec import TAG_DRAFT_KV

_MROPE_TAG_MAGIC = 0x4D525031
_STATE_TAGS: Tuple[str, ...] = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
_DRAFT_TAGS = frozenset({TAG_DRAFT_KV, "draft_indexer_kv", "draft_indexer_state"})
_NATIVE_TAGS = frozenset(set(_STATE_TAGS) | {TAG_GDN_STATE, "indexer_kv"} | set(_DRAFT_TAGS))


def read_rows(arr: Any, indices: Sequence[int]) -> Any:
    np = _np()
    raw = pd_wire.read_device_blocks(arr, np.asarray(indices, np.int32))
    if str(arr.dtype) == "bfloat16":
        import ml_dtypes

        dt = np.dtype(ml_dtypes.bfloat16)
    else:
        dt = np.dtype(str(arr.dtype))
    return np.frombuffer(raw, dtype=dt).reshape((len(indices),) + tuple(int(d) for d in arr.shape[1:])).copy()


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


def materialize_staged(runner: Any, sl: int, tails: Mapping[str, int], inputs: Mapping[str, Any], row_idx: int) -> bool:
    np, cfg, st, touched = _np(), runner.qwen38_config, runner._store, False
    if runner._decode_rs is not None and runner._decode_rs._stacked is not None:
        runner._decode_rs.disengage()
    if (bl := tails.get("linear")) is not None:
        for l in cfg.gdn_layers:
            if (pr := runner._staged["linear"].pop((bl, int(l)), None)) is not None:
                st.gdn_recurrent[int(l)] = put_rows(st.gdn_recurrent[int(l)], sl, pr[0])
                st.gdn_conv[int(l)] = put_rows(st.gdn_conv[int(l)], sl, pr[1])
                touched = True
    for tag, st_tbl, lyrs in (("ple_conv_state", st.ple_conv, cfg.ple_layers), ("indexer_state", st.ring, cfg.full_attn_layers)):
        if (bk := tails.get(tag)) is not None:
            for l in lyrs:
                if (v := runner._staged[tag].pop((bk, int(l)), None)) is not None and int(l) in st_tbl:
                    st_tbl[int(l)] = put_rows(st_tbl[int(l)], sl, v)
                    touched = True
    if (bc := tails.get("ple_ngram_ctx")) is not None and (hist := runner._staged["ple_ngram_ctx"].pop(bc, None)) is not None:
        runner._ple_history[sl] = list(hist)
        touched = True
    rope_arr = None
    if (br := tails.get("indexer_rope_positions")) is not None:
        for l in cfg.full_attn_layers:
            rv = runner._staged["indexer_rope_positions"].pop((br, int(l)), None)
            if rope_arr is None and rv is not None:
                rope_arr = rv
    if rope_arr is not None:
        touched = True
        if st is not None and 0 <= sl < st.state_slots:
            rnp = np.asarray(rope_arr, np.int32)
            if rnp.ndim == 2 and rnp.shape[0] >= 1 and rnp.shape[1] >= 3:
                st.open_blk_pos0[sl] = rnp[0, :3]
            has_magic = rnp.ndim == 2 and rnp.shape[0] >= 2 and rnp.shape[1] >= 3 and int(rnp[1, 2]) == _MROPE_TAG_MAGIC
            st.mrope_delta[sl] = np.int32(int(rnp[1, 0])) if has_magic else np.int32(0)
            st.has_mrope_delta[sl] = bool(int(rnp[1, 1])) if has_magic else False
    elif touched and st is not None and 0 <= sl < st.state_slots:
        st.open_blk_pos0[sl], st.mrope_delta[sl], st.has_mrope_delta[sl] = 0, np.int32(0), False
    cbt = inputs.get(INPUT_CACHE_BLOCK_TABLES)
    if type(cbt) is dict:
        for tag, lyrs in staged_specs(cfg):
            rows = cbt.get(tag)
            if type(rows) in (list, tuple) and row_idx < len(rows):
                for b in rows[row_idx]:
                    if b is not None and int(b) >= 0:
                        if lyrs is None:
                            runner._staged[tag].pop(int(b), None)
                        else:
                            for l in lyrs:
                                runner._staged[tag].pop((int(b), int(l)), None)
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
    runner._sync_store_to_pools()
    st, pl = runner._store, runner.pools
    if base == "indexer_kv":
        nb = pd_wire.validate_block_ids(blocks, pl.kv_num_blocks)
        nl = pd_wire.validate_layer_indices(layers, cfg.full_attn_layers, base)
        return b"".join(pd_wire.pack_opaque_blocks(read_rows(st.indexer[l] if st is not None else pl.indexer(l), nb), dtype="bfloat16") for l in nl)
    nb = pd_wire.validate_linear_blocks(blocks, unique=True)
    if base == "linear":
        nl = pd_wire.validate_layer_indices(layers, cfg.gdn_layers, base)
        sdt, cdt = str(runner.config.get("ssm_state_dtype") or "float32"), str(runner.config.get("conv_state_dtype") or "bfloat16")
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv, km1 = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim - 1
        parts: List[bytes] = []
        for l in nl:
            rec_a, conv_a = (st.gdn_recurrent[l], st.gdn_conv[l]) if st is not None else (pl.recurrent(l), pl.conv(l))
            for b in nb:
                if (b, l) in runner._staged["linear"]:
                    ssm, conv = runner._staged["linear"][(b, l)]
                elif (sl := runner._blk_to_slot.get(("linear", b))) is not None:
                    ssm, conv = read_rows(rec_a, [sl])[0], read_rows(conv_a, [sl])[0]
                else:
                    ssm, conv = np.zeros((nv, dk, dv), np.float32), np.zeros((cfg.gdn_conv_dim, km1), np.float32)
                sw, cw = pd_wire.slice_linear_tp_shard(
                    np.ascontiguousarray(ssm.swapaxes(-1, -2)), np.ascontiguousarray(conv.T), wt.tp_rank, wt.tp_size,
                    num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
                )
                parts.append(pd_wire.pack_linear_block(sw, cw, ssm_dtype=sdt, conv_dtype=cdt))
        return b"".join(parts)
    known_l, esh, edt = opaque_spec(cfg, base)
    nl = pd_wire.validate_layer_indices(layers, known_l, base)
    if base == "ple_ngram_ctx":
        keep, eos, rows = cfg.ngram_size - 1, int(cfg.eos_token_id), []
        for b in nb:
            if b in runner._staged[base]:
                src = runner._staged[base].get(b)
            elif (sl := runner._blk_to_slot.get((base, b))) is not None:
                src = runner._ple_history.get(sl)
            else:
                src = None
            h = list(src[-keep:]) if src else []
            rows.append(np.asarray([eos] * (keep - len(h)) + h, np.int64))
        return pd_wire.pack_opaque_blocks(rows, dtype=edt) * len(nl)
    out_p: List[bytes] = []
    for l in nl:
        if base == "ple_conv_state":
            rows_l = []
            for b in nb:
                if (b, l) in runner._staged[base]:
                    row_v = runner._staged[base][(b, l)]
                elif (sl := runner._blk_to_slot.get((base, b))) is not None:
                    row_v = read_rows(st.ple_conv[l] if st is not None else pl.ple_conv(l), [sl])[0]
                else:
                    row_v = np.zeros((cfg.hc_dim, cfg.ple_conv_state_len), np.float32)
                rows_l.append(np.ascontiguousarray(row_v.T))
            out_p.append(pd_wire.pack_opaque_blocks(rows_l, dtype=edt))
        elif base == "indexer_rope_positions":
            rows_rp = []
            for b in nb:
                if (srp := runner._staged[base].get((b, l))) is not None:
                    rows_rp.append(np.ascontiguousarray(srp, np.int32))
                else:
                    arr_rp = np.zeros(esh, np.int32)
                    sl = next((v for tk in (base, "indexer_state", "linear") if (v := runner._blk_to_slot.get((tk, b))) is not None), None)
                    if sl is not None and st is not None and 0 <= sl < st.state_slots:
                        arr_rp[0] = st.open_blk_pos0[sl]
                        if int(arr_rp.shape[0]) >= 2:
                            arr_rp[1, 0] = int(st.mrope_delta[sl])
                            arr_rp[1, 1] = int(bool(st.has_mrope_delta[sl]))
                            arr_rp[1, 2] = _MROPE_TAG_MAGIC
                    rows_rp.append(arr_rp)
            out_p.append(pd_wire.pack_opaque_blocks(rows_rp, dtype=edt))
        else:
            arr_i, c = np.zeros((len(nb),) + esh, np.float32), cfg.indexer_compress_ratio
            for i, b in enumerate(nb):
                if (rg := runner._staged[base].get((b, l))) is not None:
                    arr_i[i, :c] = rg[:c]
                elif st is not None and l in st.ring and (sl := runner._blk_to_slot.get((base, b))) is not None:
                    arr_i[i, :c] = read_rows(st.ring[l], [sl])[0]
            out_p.append(pd_wire.pack_opaque_blocks(arr_i, dtype=edt))
    return b"".join(out_p)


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
        runner._sync_store_to_pools(disengage_rs=True)
        for i, l in enumerate(nl):
            unp = pd_wire.unpack_opaque_blocks(mv[i * lseg : (i + 1) * lseg], count=len(nb), elem_shape=(pb, di), dtype="bfloat16").astype(np.float32)
            runner.pools.replace_indexer(l, put_rows(runner.pools.indexer(l), nb, unp))
        runner._sync_pools_to_store(nb)
        return len(mv)
    nb = pd_wire.validate_linear_blocks(blocks, unique=True)
    if base == "linear":
        nl = pd_wire.validate_layer_indices(layers, cfg.gdn_layers, base)
        sdt, cdt = str(runner.config.get("ssm_state_dtype") or "float32"), str(runner.config.get("conv_state_dtype") or "bfloat16")
        tb = len(nl) * len(nb)
        if len(mv) % tb:
            raise ValueError(f"linear payload size {len(mv)} not divisible by {tb}")
        bb = len(mv) // tb
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv, km1 = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim - 1
        lk, lv = nk // wt.tp_size, nv // wt.tp_size
        qkv_l = 2 * lk * dk + lv * dv
        eff_sdt, pos = pd_wire.resolve_linear_ssm_dtype(bb, lv * dv * dk, km1 * qkv_l * kv_pools.dtype_itemsize(cdt), ssm_dtype=sdt), 0
        for l in nl:
            for b in nb:
                sw, cw = pd_wire.unpack_linear_block(mv[pos : pos + bb], ssm_shape=(lv, dv, dk), conv_shape=(km1, qkv_l), ssm_dtype=eff_sdt, conv_dtype=cdt)
                pos += bb
                sr = np.ascontiguousarray(sw.astype(np.float32).swapaxes(-1, -2))
                cr = np.ascontiguousarray(cw.astype(np.float32).T)
                if wt.tp_size > 1:
                    cs, cc = runner._staged["linear"].get((b, l), (np.zeros((nv, dk, dv), np.float32), np.zeros((cfg.gdn_conv_dim, km1), np.float32)))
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


def kv_wire_layers(runner: Any, tag: Optional[str]) -> Dict[int, kv_pools.LayerReadyGroup]:
    if (wt := parse_native_tag(tag)) is not None:
        cfg, st, pl, base = runner.qwen38_config, runner._store, runner.pools, wt.base
        if base in _DRAFT_TAGS:
            return {0: kv_pools.LayerReadyGroup(list(runner._mtp_device_obj._pools) if runner._mtp_device_obj is not None else [])}
        if base == "linear":
            lyrs = cfg.gdn_layers
            pick = lambda li: (st.gdn_recurrent.get(li), st.gdn_conv.get(li)) if st is not None else ((pl.recurrent(li), pl.conv(li)) if pl is not None else ())
        elif base in ("ple_conv_state", "ple_ngram_ctx"):
            lyrs = cfg.ple_layers
            pick = lambda li: (st.ple_conv.get(li),) if st is not None else ((pl.ple_conv(li),) if pl is not None else ())
        else:
            lyrs = cfg.full_attn_layers
            pick = lambda li: (st.indexer.get(li), st.ring.get(li)) if st is not None else ((pl.indexer(li),) if pl is not None else ())
        return {int(l): kv_pools.LayerReadyGroup([a for a in pick(int(l)) if a is not None]) for l in lyrs}
    desc, _ = runner._pd_kv_wire_adapter().parse(tag)
    st, out = runner._store, {}
    for li in (int(l) for l in desc.known_layers()):
        arrs = list(desc.get_arrays(li))
        if st is not None:
            extras = (st.qsa_k.get(li), st.qsa_v.get(li)) if desc.tag == TAG_QSA_KV else (st.indexer.get(li),)
            arrs.extend(ex for ex in extras if ex is not None and not any(ex is a for a in arrs))
        out[li] = kv_pools.LayerReadyGroup(arrs)
    return out


__all__ = [
    "_DRAFT_TAGS", "_MROPE_TAG_MAGIC", "_NATIVE_TAGS", "_STATE_TAGS", "draft_wire_target",
    "kv_wire_layers", "kv_wire_read", "kv_wire_write", "materialize_staged", "opaque_spec",
    "parse_native_tag", "put_rows", "read_rows", "staged_specs",
]
