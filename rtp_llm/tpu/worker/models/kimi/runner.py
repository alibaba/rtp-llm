# -*- coding: utf-8 -*-
"""Kimi-Linear PD KV wire mixin, KDA slot lifecycle, SPMD wiring, and KimiRunner."""
from __future__ import annotations

from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY,
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_MODE,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.runtime import batch_meta, bf16_wire, kv_pools, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.server import kv_copy_skipped_ack
from rtp_llm.tpu.worker.models.kimi.config import (
    KDA_STATE_SLOTS_INPUT,
    PENDING,
    TAG_KDA_STATE,
    TAG_MLA_KV,
    KimiConfig,
    KimiMtpConfig,
    KimiPendingError,
    _jax_triad,
    bind_pools,
    build_layer_routes,
    memory_summary,
    order_tpu_ring_devices,
    pack_conv_pool_tp_order,
    parse_pools,
    pool_gdn_layout,
    pools_state_panel,
    require_worker_jax,
    resolve_cuda_graph_config,
    resolve_kimi_parallel_plan,
    spmd_tp_size,
    state_pool_bytes,
    unpack_conv_pool_tp_order,
)
from rtp_llm.tpu.worker.models.kimi.exec_spmd import KimiSpmdEngine, whole_step_cache_stats
from rtp_llm.tpu.worker.models.kimi.mtp import KimiMtpSpmdExecutor, _load_or_random_mtp_head
from rtp_llm.tpu.worker.models.kimi.weights import (
    KimiDevicePools,
    has_shard_index,
    layer_slice_plan,
    load_device_layers,
    load_shard_refs,
)

_TAG_ALIASES = {"full": TAG_MLA_KV, "default": TAG_MLA_KV}
_VALID_TAGS = (TAG_MLA_KV, TAG_KDA_STATE, "linear")


def fast_slice_last_tokens(runner: Any, h_dev: Any, lt_idx: Sequence[int], n_rows: int) -> Optional[Any]:
    if len(lt_idx) != 1 or not pd_wire.is_jax_array(h_dev):
        return None
    from jax.sharding import NamedSharding

    sh = h_dev.sharding
    if type(sh) is not NamedSharding or sh.mesh is None:
        return None
    mesh = sh.mesh
    jax, jnp, _ = _jax_triad()
    cache = runner._last_tok_slice_cache
    sk = (spmd_mesh.device_ids(list(mesh.devices.flat)), tuple(mesh.axis_names), str(sh.spec), int(n_rows), int(h_dev.shape[1]), str(h_dev.dtype))
    fn = cache.get(sk)
    if fn is None:
        fn = jax.jit(lambda h, ix: h[ix], out_shardings=spmd_mesh.make_sharding(mesh, ()))
        cache[sk] = fn
    return fn(h_dev, jnp.asarray([int(lt_idx[0])], dtype=jnp.int32))


def _req_pools(r: Any) -> Any:
    if r.pools is None:
        raise NotImplementedError("KimiRunner PD wire requires initialized runner.pools (call init())")
    return r.pools


def _parse_wt(tag: Any) -> Any:
    norm = tag.strip().lower() if type(tag) is str else tag
    return pd_wire.parse_wire_tag(norm, _VALID_TAGS, aliases=_TAG_ALIASES, default_tag=TAG_MLA_KV, label="kimi")


def _arr_np_dt(arr: Any) -> Any:
    import numpy as np

    return np.uint16 if "bfloat16" in str(arr.dtype) else np.dtype(str(arr.dtype))


def _active_tp(r: Any, pools: Any, layer: int) -> int:
    if type(pools) is KimiDevicePools:
        return max(1, int(pools._spmd_conv_packed_tp))
    pp = r.parallel_plan
    if r._spmd_engine is None or pp is None:
        return 1
    tp = max(int(pp.mode_cfg.prefill_tp_size), int(pp.mode_cfg.decode_tp_size))
    if tp <= 1:
        return 1
    from jax.sharding import NamedSharding

    c0 = pools.conv(layer)
    if pd_wire.is_jax_array(c0) and type(c0.sharding) is NamedSharding and any(ax == "tp" for ax in tuple(c0.sharding.spec)):
        return tp
    return 1


def _conv_tp_bytes(c0: Any, raw: bytes, cnt: int, tp: int, gdn: bool, pack: bool) -> bytes:
    if tp <= 1:
        return raw
    import numpy as np

    fn = pack_conv_pool_tp_order if pack else unpack_conv_pool_tp_order
    arr = np.frombuffer(raw, dtype=_arr_np_dt(c0)).reshape((cnt,) + tuple(c0.shape[1:]))
    return np.ascontiguousarray(fn(arr, tp, gdn, xp=np)).tobytes()


def _bind_kda_blk(runner: Any, blk: int, slot: int) -> None:
    b, s = int(blk), int(slot)
    prev = runner._kda_blk_to_slot.get(b)
    if prev is not None and prev != s and prev in runner._kda_slot_to_blks:
        runner._kda_slot_to_blks[prev].discard(b)
    runner._kda_blk_to_slot[b] = s
    runner._kda_slot_to_blks.setdefault(s, set()).add(b)


def _release_kda_request(runner: Any, request_id: Any) -> bool:
    rk = str(request_id)
    sl = runner._kda_wire_book.pop(rk, None)
    if sl is None:
        return False
    runner._kda_wire_meta.pop(rk, None)
    runner._kda_skip_zero_slots.discard(sl)
    runner._kda_churn_zero_slots.discard(sl)
    for b in runner._kda_slot_to_blks.pop(sl, ()):
        if runner._kda_blk_to_slot.get(b) == sl:
            runner._kda_blk_to_slot.pop(b, None)
    return True


def _linear_prep(runner: Any, pools: Any, wt: Any, blocks: Any, layers: Any, *, unique: bool) -> Tuple[Any, ...]:
    if wt.scale_bytes != 0:
        raise NotImplementedError("kimi linear cache has no scale plane")
    nb = pd_wire.validate_linear_blocks(blocks, unique=unique)
    nl = pd_wire.validate_layer_indices(layers, pools.binding.kda_state.layers, label="linear", unique=False)
    gdn = bool(runner.pool_gdn_layout)
    cfg_m = runner.config or {}
    rsh = tuple(int(x) for x in pools.recurrent(nl[0]).shape[1:])
    csh = tuple(int(x) for x in pools.conv(nl[0]).shape[1:])
    if wt.tp_size > 1 and (rsh[0] % wt.tp_size != 0 or (rsh[0] * rsh[1]) % wt.tp_size != 0):
        raise ValueError(f"linear TP={wt.tp_size} incompatible with heads={rsh[0]}")
    return (
        nb,
        nl,
        rsh[0],
        rsh[1],
        csh[0] if gdn else csh[1],
        csh[1] if gdn else csh[0],
        gdn,
        str(cfg_m.get("ssm_state_dtype") or "float32"),
        str(cfg_m.get("conv_state_dtype") or "bfloat16"),
    )


def _val_pool_rw(pools: Any, wt: Any, blocks: Any, layers: Any, unique: bool) -> Tuple[bool, List[int], List[int], Any]:
    import numpy as np

    is_mla = wt.base == TAG_MLA_KV
    sp = pools.binding.mla_latent if is_mla else pools.binding.kda_state
    ids = pd_wire.validate_block_ids(blocks, int(sp.num_blocks if is_mla else sp.num_slots), label=("block" if is_mla else "slot"), unique=unique)
    nl = pd_wire.validate_layer_indices(layers, sp.layers, label=wt.base, unique=False)
    return is_mla, ids, nl, np.asarray(ids, np.int32)


def kimi_kv_layers(runner: Any, tag: str = TAG_MLA_KV) -> Dict[int, Any]:
    pools, wt = _req_pools(runner), _parse_wt(tag)
    if wt.base == TAG_MLA_KV:
        return {int(l): pools.latent(int(l)) for l in pools.binding.mla_latent.layers}
    return {int(l): kv_pools.LayerReadyGroup((pools.recurrent(int(l)), pools.conv(int(l)))) for l in pools.binding.kda_state.layers}


def kimi_kv_read(runner: Any, blocks: List[int], layers: Optional[List[int]] = None, tag: str = TAG_MLA_KV) -> bytes:
    import numpy as np

    pools, wt = _req_pools(runner), _parse_wt(tag)
    if wt.base == "linear":
        nb, nl, h, d, km1, qkv, gdn, sdt, cdt = _linear_prep(runner, pools, wt, blocks, layers, unique=False)
        tp = _active_tp(runner, pools, nl[0])
        parts: List[bytes] = []
        for l in nl:
            rc, cc = pools.recurrent(l), pools.conv(l)
            is_bf = "bfloat16" in str(cc.dtype)
            for b in nb:
                sp = runner._kda_staged_linear.get((b, l))
                if sp is not None:
                    ssm_w, conv_w = sp
                elif (sl := runner._kda_blk_to_slot.get(b)) is not None:
                    idx = np.asarray([sl], np.int32)
                    rr = np.frombuffer(pd_wire.read_device_blocks(rc, idx), dtype=np.float32).reshape(rc.shape[1:])
                    cr_raw = _conv_tp_bytes(cc, pd_wire.read_device_blocks(cc, idx), 1, tp, gdn, False)
                    cr = np.frombuffer(cr_raw, dtype=_arr_np_dt(cc)).reshape(cc.shape[1:])
                    cf = bf16_wire.bf16_u16_to_f32(cr) if is_bf else cr
                    ssm_w = np.ascontiguousarray(np.swapaxes(rr, 1, 2) if gdn else rr)
                    conv_w = np.ascontiguousarray(cf if gdn else cf.T)
                else:
                    ssm_w = np.zeros((h, d, d), np.float32)
                    conv_w = np.zeros((km1, qkv), np.float32)
                ssm_w, conv_w = pd_wire.slice_linear_tp_shard(ssm_w, conv_w, wt.tp_rank, wt.tp_size, num_k_heads=h, num_v_heads=h, k_dim=d, v_dim=d)
                parts.append(pd_wire.pack_linear_block(ssm_w, conv_w, ssm_dtype=sdt, conv_dtype=cdt))
        return b"".join(parts)
    is_mla, ids, nl, idx = _val_pool_rw(pools, wt, blocks, layers, False)
    if is_mla:
        return b"".join(pd_wire.read_device_blocks(pools.latent(l), idx) for l in nl)
    gdn = bool(runner.pool_gdn_layout)
    tp = _active_tp(runner, pools, nl[0]) if nl else 1
    return b"".join(
        pd_wire.read_device_blocks(pools.recurrent(l), idx)
        + _conv_tp_bytes(pools.conv(l), pd_wire.read_device_blocks(pools.conv(l), idx), len(ids), tp, gdn, False)
        for l in nl
    )


def kimi_kv_write(runner: Any, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: str = TAG_MLA_KV) -> int:
    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    import numpy as np

    pools, wt, mv = _req_pools(runner), _parse_wt(tag), memoryview(payload)
    pos = 0
    if wt.base == "linear":
        nb, nl, h, d, km1, qkv, _, sdt, cdt = _linear_prep(runner, pools, wt, blocks, layers, unique=True)
        tot = len(nl) * len(nb)
        if len(mv) % tot != 0:
            raise ValueError(f"linear payload size {len(mv)} not divisible by layers*blocks={tot}")
        bb = len(mv) // tot
        hl = h // wt.tp_size
        pl = (h * d) // wt.tp_size
        eff_sdt = pd_wire.resolve_linear_ssm_dtype(bb, hl * d * d, km1 * 3 * pl * kv_pools.dtype_itemsize(cdt), sdt)
        staged = runner._kda_staged_linear
        for l in nl:
            for b in nb:
                ssm_w, conv_w = pd_wire.unpack_linear_block(
                    mv[pos : pos + bb], ssm_shape=(hl, d, d), conv_shape=(km1, 3 * pl), ssm_dtype=eff_sdt, conv_dtype=cdt
                )
                pos += bb
                sf = np.ascontiguousarray(ssm_w, np.float32)
                cf = np.ascontiguousarray(conv_w, np.float32)
                if wt.tp_size > 1:
                    cs, cc = staged.get((b, l), (np.zeros((h, d, d), np.float32), np.zeros((km1, qkv), np.float32)))
                    sf, cf = pd_wire.reassemble_linear_tp_shard(cs, cc, sf, cf, wt.tp_rank, wt.tp_size, num_k_heads=h, num_v_heads=h, k_dim=d, v_dim=d)
                staged[(b, l)] = (sf, cf)
        return len(mv)
    is_mla, ids, nl, idx = _val_pool_rw(pools, wt, blocks, layers, True)
    if is_mla:
        bb = pd_wire.arr_block_nbytes(pools.latent(nl[0])) * len(ids)
        if len(mv) != bb * len(nl):
            raise ValueError(f"payload size {len(mv)} != expected {bb * len(nl)}")
        for l in nl:
            pools.replace_latent(l, pd_wire.write_device_blocks(pools.latent(l), idx, bytes(mv[pos : pos + bb]), count=len(ids)))
            pos += bb
        return pos
    gdn = bool(runner.pool_gdn_layout)
    tp = _active_tp(runner, pools, nl[0]) if nl else 1
    rb = pd_wire.arr_block_nbytes(pools.recurrent(nl[0])) * len(ids)
    cb = pd_wire.arr_block_nbytes(pools.conv(nl[0])) * len(ids)
    if len(mv) != (rb + cb) * len(nl):
        raise ValueError(f"payload size {len(mv)} != expected {(rb + cb) * len(nl)}")
    for l in nl:
        pools.replace_recurrent(l, pd_wire.write_device_blocks(pools.recurrent(l), idx, bytes(mv[pos : pos + rb]), count=len(ids)))
        pos += rb
        conv_b = _conv_tp_bytes(pools.conv(l), bytes(mv[pos : pos + cb]), len(ids), tp, gdn, True)
        pools.replace_conv(l, pd_wire.write_device_blocks(pools.conv(l), idx, conv_b, count=len(ids)))
        pos += cb
    return pos


def _materialize_staged_kda(runner: Any, pools: Any, slot: int, tail: int, row_blks: Sequence[int]) -> bool:
    import numpy as np

    staged = runner._kda_staged_linear
    layers = sorted(int(l) for l in pools.binding.kda_state.layers)
    if not any((tail, l) in staged for l in layers):
        return False
    gdn = bool(runner.pool_gdn_layout)
    idx = np.asarray([int(slot)], np.int32)
    tp = _active_tp(runner, pools, layers[0]) if layers else 1
    for l in layers:
        pair = staged.get((tail, l))
        if pair is not None:
            rc, cc = pools.recurrent(l), pools.conv(l)
            r_bytes = np.ascontiguousarray(np.swapaxes(pair[0], 1, 2) if gdn else pair[0]).tobytes()
            pools.replace_recurrent(l, pd_wire.write_device_blocks(rc, idx, r_bytes, count=1))
            ca = np.ascontiguousarray(pair[1] if gdn else pair[1].T)
            ca_raw = (bf16_wire.f32_to_bf16_u16(ca) if "bfloat16" in str(cc.dtype) else ca.astype(_arr_np_dt(cc), copy=False)).tobytes()
            pools.replace_conv(l, pd_wire.write_device_blocks(cc, idx, _conv_tp_bytes(cc, ca_raw, 1, tp, gdn, True), count=1))
    for b in set(row_blks) | {tail}:
        for l in layers:
            staged.pop((int(b), l), None)
    return True


def _alloc_slot(
    runner: Any, book: Dict[str, int], extra: Set[int], bt: Sequence[int], *, cap_pr: Optional[int] = None, active: Optional[Set[int]] = None
) -> int:
    pools = _req_pools(runner)
    cap = int(pools.binding.kda_state.num_slots)
    used = set(book.values()) | set(runner._kda_blk_to_slot.values()) | set(extra) | {0}
    bal = active if active is not None else (set(book.values()) | set(extra))
    pp = runner.parallel_plan
    if (
        pp is not None
        and pp.mode_cfg.uses_dp
        and pp.kv_layout == "page_sharded"
        and (dp := int(pp.mode_cfg.decode_dp_size)) > 1
        and cap % dp == 0
        and (nb := int(pools.binding.mla_latent.num_blocks)) % dp == 0
    ):
        ppr, spr = nb // dp, cap // dp
        cnts = [sum(1 for s in bal if s > 0 and min(dp - 1, s // spr) == r) for r in range(dp)]
        pref_r = min(dp - 1, int(bt[0]) // ppr) if bt else -1
        order = (
            ([pref_r] if (pref_r >= 0 and (cap_pr is None or cnts[pref_r] < cap_pr)) else [])
            + ([r for r in range(dp) if cnts[r] < cap_pr] if cap_pr is not None else [])
            + sorted(range(dp), key=lambda x: (cnts[x], x))
        )
        for rk in dict.fromkeys(order):
            hit = next((s for s in range(max(1, rk * spr), min(cap, (rk + 1) * spr)) if s not in used), None)
            if hit is not None:
                return hit
    hit = next((s for s in range(1, cap) if s not in used), None)
    if hit is not None:
        return hit
    raise RuntimeError(f"kimi kda_state slots exhausted (state_slots={cap})")


def resolve_kda_batch_inputs(runner: Any, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    if type(inputs) not in (dict, MappingProxyType):
        return inputs
    rids = batch_meta.explicit_row_request_ids(inputs)
    seq_lens = inputs.get(INPUT_SEQ_LENS) or ()
    cbt = inputs.get(INPUT_CACHE_BLOCK_TABLES)
    n = len(seq_lens)
    lin_rows = [
        [int(b) for b in cbt["linear"][i] if b is not None and int(b) >= 0]
        if (type(cbt) is dict and type(cbt.get("linear")) in (list, tuple) and i < len(cbt["linear"]) and type(cbt["linear"][i]) in (list, tuple))
        else []
        for i in range(n)
    ]
    tails = [batch_meta.cache_block_tail(inputs, "linear", i) for i in range(n)]
    if (all(r is None for r in rids) and all(t is None for t in tails)) or runner.pools is None:
        return dict(inputs)
    has_sl = KDA_STATE_SLOTS_INPUT in inputs
    book = runner._kda_wire_book
    pools = runner.pools
    cu_q = inputs.get(INPUT_CU_SEQLENS) or ()
    tables = inputs.get(INPUT_BLOCK_TABLES) or ()
    churn = runner._kda_churn_zero_slots
    fresh_s = set(batch_meta.fresh_request_rows(inputs))
    if not has_sl and (str(inputs.get(INPUT_MODE, MODE_DECODE)) == MODE_DECODE or bool(inputs.get(INPUT_IS_TARGET_VERIFY))) and rids and all(r is not None for r in rids):
        live = {str(r) for r in rids}
        for rk in [k for k in book if k not in live]:
            _release_kda_request(runner, rk)
    given = list(inputs.get(KDA_STATE_SLOTS_INPUT) or ()) if has_sl else []
    pp = runner.parallel_plan
    dp = int(pp.mode_cfg.decode_dp_size) if (pp is not None and pp.mode_cfg.uses_dp) else 1
    act_r = [r for r in rids if r is not None]
    cap_pr = ((len(act_r) + dp - 1) // dp) if (dp > 1 and sum(1 for r in act_r if str(r) not in book) >= dp) else None
    act_s = {book[str(r)] for r in act_r if str(r) in book}
    slots: List[Optional[int]] = []
    used_b: Set[int] = set()
    for i in range(n):
        rid = rids[i] if i < len(rids) else None
        tail = tails[i]
        lb = lin_rows[i]
        is_fr = i in fresh_s
        if rid is None and tail is None:
            slots.append(None)
            continue
        rk = str(rid) if rid is not None else None
        bt = tuple(int(b) for b in (tables[i] if i < len(tables) else ()))
        if has_sl:
            if i >= len(given) or given[i] is None:
                continue
            sl = int(given[i])
            if not is_fr and tail is not None and _materialize_staged_kda(runner, pools, sl, tail, lb):
                runner._kda_skip_zero_slots.add(sl)
                churn.discard(sl)
        else:
            has_st = (not is_fr) and tail is not None and any((tail, int(l)) in runner._kda_staged_linear for l in pools.binding.kda_state.layers)
            sl_found = book.get(rk) if rk is not None else None
            if sl_found is None and not is_fr and lb:
                sl_found = next((runner._kda_blk_to_slot[b] for b in reversed(lb) if b in runner._kda_blk_to_slot), None)
            if has_st:
                sl = _alloc_slot(runner, book, used_b, bt, cap_pr=cap_pr, active=act_s) if (sl_found is None or sl_found in used_b) else sl_found
                _materialize_staged_kda(runner, pools, sl, tail, lb)
                runner._kda_skip_zero_slots.add(sl)
                churn.discard(sl)
            elif sl_found is None or (is_fr and sl_found in used_b):
                sl = _alloc_slot(runner, book, used_b, bt, cap_pr=cap_pr, active=act_s)
                runner._kda_skip_zero_slots.discard(sl)
                if not is_fr and int(seq_lens[i]) > 0:
                    churn.add(sl)
            else:
                sl = sl_found
            slots.append(sl)
        if rk is not None:
            book[rk] = sl
            q_inc = (int(cu_q[i + 1]) - int(cu_q[i])) if i + 1 < len(cu_q) else 1
            runner._kda_wire_meta[rk] = (bt, int(seq_lens[i]) + q_inc)
        if tail is not None:
            _bind_kda_blk(runner, tail, sl)
        used_b.add(sl)
        act_s.add(sl)
    return dict(inputs) if has_sl else {**inputs, KDA_STATE_SLOTS_INPUT: slots}


class KimiPdKvWireMixin:
    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: str = TAG_MLA_KV) -> bytes:
        return kimi_kv_read(self, blocks, layers, tag=tag)

    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: str = TAG_MLA_KV) -> int:
        return kimi_kv_write(self, blocks, layers, payload, tag=tag)

    def kv_layers(self, tag: str = TAG_MLA_KV) -> Dict[int, Any]:
        return kimi_kv_layers(self, tag=tag)

    def release_request(self, request_id: Any) -> bool:
        return _release_kda_request(self, request_id)


def fresh_assignment_slots(inputs: Mapping[str, Any]) -> List[int]:
    if inputs.get(INPUT_MODE, MODE_DECODE) != MODE_PREFILL or inputs.get(KDA_STATE_SLOTS_INPUT) is None:
        return []
    sl = inputs.get(INPUT_SEQ_LENS) or []
    fr = set(batch_meta.fresh_request_rows(inputs))
    return [int(s) for i, s in enumerate(inputs[KDA_STATE_SLOTS_INPUT]) if (i in fr or i >= len(sl)) and type(s) is int and int(s) >= 1]


def release_clear_fresh_slots(runner: Any, inputs: Mapping[str, Any]) -> List[int]:
    skip = runner._kda_skip_zero_slots
    churn = runner._kda_churn_zero_slots
    fresh: List[int] = []
    for s in fresh_assignment_slots(inputs):
        if s in skip:
            skip.discard(s)
        else:
            fresh.append(s)
    if churn:
        for s in sorted(churn):
            if s >= 1 and s not in fresh and s not in skip:
                fresh.append(s)
        churn.clear()
    if fresh and runner.pools is not None:
        runner.pools.zero_state_slots(fresh)
    runner._last_slot_release_clear = fresh
    return fresh


def on_kimi_async_reset(runner: Any, dropped: Any) -> None:
    del dropped
    runner._future_token_ids_map = None
    runner._kda_wire_book.clear()
    runner._kda_wire_meta.clear()
    runner._kda_skip_zero_slots.clear()
    runner._kda_churn_zero_slots.clear()
    if type(runner) is KimiRunner:
        runner._kda_blk_to_slot.clear()
        runner._kda_slot_to_blks.clear()
        runner._kda_staged_linear.clear()
    if runner.pools is not None:
        runner.pools.reset_all()


def init_spmd_sharding(runner: Any, devices: Sequence[Any], *, tp_hint: int = 1) -> KimiSpmdEngine:
    cfg_map = runner.config
    devs = order_tpu_ring_devices(list(devices), cfg_map)
    pp = runner.parallel_plan or resolve_kimi_parallel_plan(
        runner.kimi_config, cfg_map if cfg_map is not None else {"spmd_tp": int(tp_hint)}, visible_devices=len(devs)
    )
    cg = runner.cuda_graph_config or resolve_cuda_graph_config(cfg_map)
    mc = pp.mode_cfg
    anchor = runner.device
    if not pp.is_spmd or max(1, int(mc.stage_devices_count)) == 1:
        chosen = [anchor] if anchor is not None else devs[:1]
    else:
        chosen = devs[: max(1, int(mc.stage_devices_count))]
    eng = KimiSpmdEngine(
        runner.kimi_config,
        max(1, int(tp_hint), mc.prefill_tp_size, mc.decode_tp_size),
        chosen,
        gdn_layout=bool(runner.pool_gdn_layout),
        cfg_map=cfg_map,
        parallel_plan=pp,
        cuda_graph_config=cg,
    )
    runner._spmd_engine = eng
    runner._layer_exec = runner.layer_exec = eng.layer_exec
    return eng


def arm_spmd_compile_cache(runner: Any, eng: Any) -> None:
    cm = dict(runner.config or {})
    if not cm.get("jit_cache_dir") and not cm.get("warmup_whole_step"):
        return
    cc = runner._arm_compile_cache(
        model_dir=str(runner.model_path),
        buckets=list(runner.decode_buckets) or [1],
        pages_per_seq=max(1, int(runner.mla_num_blocks)),
        num_layers=int(runner.kimi_config.num_hidden_layers),
        page_size=int(runner.mla_page_tokens),
        num_pages=int(runner.mla_num_blocks),
        cfg_map=cm,
    )
    cc.precompile_workers = int(runner.cuda_graph_config.precompile_workers)
    is_tpu_cg = eng is not None and any(d.platform == "tpu" for d in eng.devices) and (runner.cuda_graph_config.enable_cuda_graph or runner.cuda_graph_config.aot_dispatch)
    routes = tuple(runner.routes)
    if (cm.get("warmup_whole_step") or is_tpu_cg) and runner._device_weights is not None and eng is not None and routes:
        runner._warmup_summary = eng.warmup_whole_step(weights=runner._device_weights, pools=runner.pools, routes=routes, compile_cache=cc)


def _spmd_device_fwd(
    runner: Any,
    inputs: Mapping[str, Any],
    routes: Sequence[Any],
    mode: str,
    entries: Mapping[str, Any],
    *,
    tp_hint: int = 1,
    capture_aux: bool = False,
    token_resolver: Optional[Callable[[Any], Any]] = None,
) -> Tuple[Any, Optional[Any], Dict[str, Any]]:
    if runner._device_weights is None:
        raise RuntimeError("SPMD forward missing _device_weights")
    eng0 = runner._spmd_engine
    if eng0 is not None and eng0.gdn_layout == bool(runner.pool_gdn_layout):
        eng = eng0
    else:
        eng = init_spmd_sharding(
            runner,
            spmd_mesh.select_worker_devices(require_worker_jax().devices(), runner.config),
            tp_hint=max(1, int(tp_hint), spmd_tp_size(runner.config)),
        )
    raw_sl = inputs.get(KDA_STATE_SLOTS_INPUT)
    n_seq = max(0, (len(inputs[INPUT_CU_SEQLENS]) - 1) if inputs.get(INPUT_CU_SEQLENS) else 0)
    return eng.forward_trunk_device(
        weights=runner._device_weights,
        pools=runner.pools,
        token_ids=inputs[INPUT_TOKEN_IDS],
        routes=routes,
        seq_lens=inputs[INPUT_SEQ_LENS],
        cu_q=inputs[INPUT_CU_SEQLENS],
        block_tables=inputs[INPUT_BLOCK_TABLES],
        kda_slots=list(raw_sl) if raw_sl is not None else [None] * n_seq,
        gmm_entry=entries.get("gmm_grouped_moe"),
        mode=str(inputs.get(INPUT_MODE) or mode),
        capture_aux=capture_aux,
        token_resolver=token_resolver,
    )


def run_spmd_numeric_forward(
    runner: Any, inputs: Mapping[str, Any], plan: Any, entries: Mapping[str, Any], tp_size: int
) -> Dict[str, Any]:
    subst = runner.token_substitutor if type(runner) is KimiRunner else None
    tok_res = runner.resolve_device_input_ids if (subst is not None and subst.enabled) else None
    hidden, aux_dev, _ = _spmd_device_fwd(
        runner,
        inputs,
        plan.routes,
        plan.mode,
        entries,
        tp_hint=int(tp_size),
        capture_aux=bool(inputs.get(INPUT_CAPTURE_AUX_HIDDEN, False)),
        token_resolver=tok_res,
    )
    data, dt, shape = bf16_wire.jax_to_wire(hidden)
    if len(shape) != 2 or shape[0] != int(plan.total_tokens):
        raise RuntimeError(f"SPMD trunk output {shape} != ({plan.total_tokens}, {runner.kimi_config.hidden_size})")
    out: Dict[str, Any] = {"hidden_states": (data, dt, shape)}
    if aux_dev is not None:
        out[AUX_HIDDEN_STATES_KEY] = bf16_wire.jax_to_wire(aux_dev)
    return out


class KimiRunner(KimiPdKvWireMixin, TpuSpmdRunner):
    name = "kimi_runner"
    kv_copy_skip_reason = "kimi device pools are not constructed (control-plane lane): no block-addressable mla_kv store exists"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self._plan_ready = False
        self._device_ready = False
        self.mtp_enabled = False
        self.weights_ready = False
        self.model_path = ""
        self.device_index = 0
        self.pool_gdn_layout = True
        self.mtp_head_weights = "fabricated_random"
        self.routes: Tuple[Any, ...] = ()
        self.decode_buckets: List[int] = []
        self.prefill_token_buckets: List[int] = []
        self._last_slot_release_clear: List[int] = []
        self._last_tok_slice_cache: Dict[Any, Any] = {}
        self._kda_wire_book: Dict[str, int] = {}
        self._kda_wire_meta: Dict[str, Any] = {}
        self._kda_skip_zero_slots: Set[int] = set()
        self._kda_churn_zero_slots: Set[int] = set()
        self._kda_blk_to_slot: Dict[int, int] = {}
        self._kda_slot_to_blks: Dict[int, Set[int]] = {}
        self._kda_staged_linear: Dict[Tuple[int, int], Any] = {}
        self.kimi_config: Any = None
        self._full_kimi_config: Any = None
        self.pools: Any = None
        self.device: Any = None
        self.state_slots: Any = None
        self.state_pool_bytes: Any = None
        self.state_compact: Any = None
        self.mla_num_blocks: Any = None
        self.mla_page_tokens: Any = None
        self.mtp_num_blocks: Any = None
        self.mtp_draft_page_tokens: Any = None
        self._mtp_cfg: Any = None
        self.mtp_proposer: Any = None
        self._mtp_spmd_exec: Any = None
        self.draft_kv: Any = None
        self._weights_summary: Any = None
        self._device_weights: Any = None
        self._spmd_engine: Any = None
        self._layer_exec: Any = None
        self.layer_exec: Any = None
        self.parallel_plan: Any = None
        self.cuda_graph_config: Any = None
        self._warmup_summary: Any = None

    def _plan_mtp(self) -> None:
        self.mtp_enabled = self.mtp_num_blocks is not None
        c = self.kimi_config
        if self.mtp_enabled:
            self._mtp_cfg = KimiMtpConfig.fabricated(
                c.hidden_size,
                c.vocab_size,
                rms_norm_eps=c.rms_norm_eps,
                rope_theta=(c.rope_theta if c.rope_theta is not None else 10000.0),
                num_hidden_layers=c.num_hidden_layers,
            )
        else:
            self._mtp_cfg = None

    def init_plan(self) -> None:
        cfg = self.config
        mp = cfg.get("model_path")
        if type(mp) is not str or not mp:
            raise ValueError("init config requires model_path (str)")
        self.model_path = mp
        p = parse_pools(cfg)
        self.state_slots = p.state_slots
        self.state_compact = p.state_compact
        self.mla_num_blocks = p.mla_num_blocks
        self.mla_page_tokens = p.mla_page_tokens
        self.mtp_num_blocks = p.mtp_draft_num_blocks
        self.mtp_draft_page_tokens = p.mtp_draft_page_tokens
        self.page_size = self.mla_page_tokens
        allow_nextn = self.mtp_num_blocks is not None
        self.kimi_config = self._full_kimi_config = KimiConfig.from_checkpoint(mp, allow_nextn=allow_nextn)
        hack = cfg.get("hack_layer_num")
        if hack is not None:
            self.kimi_config = self.kimi_config.with_hack_layer_num(hack, allow_nextn=allow_nextn)
        c = self.kimi_config
        self.routes = build_layer_routes(c)
        self.layers = tuple(range(c.num_hidden_layers))
        self.pool_gdn_layout = pool_gdn_layout(cfg)
        self.state_pool_bytes = state_pool_bytes(c, self.state_slots, gdn_conv_f32=self.pool_gdn_layout)
        self._plan_mtp()
        self.weights_ready = False
        self._weights_ready = False
        self._weights_summary = None
        self._device_weights = None
        rw = max(1, int(cfg.get("mtp_gen_num_per_cycle") or cfg.get("gen_num_per_cycle") or 1))
        self._init_async_runner(
            cfg,
            chain_name="kimi_async",
            capacity=max(1, int(self.state_slots)),
            row_width=rw,
            reset_fn=lambda dropped: on_kimi_async_reset(self, dropped),
        )
        self._plan_ready = True

    def _init_mtp(self) -> None:
        if self.mtp_num_blocks is None:
            return
        if self._device_weights is None:
            raise RuntimeError("MTP draft requires device embed weights (weights_ready=False)")
        head, kind = _load_or_random_mtp_head(self.model_path, self._mtp_cfg, seed=0)
        eng, cg = self._spmd_engine, self.cuda_graph_config
        ex = KimiMtpSpmdExecutor(
            cfg=self._mtp_cfg,
            head=head,
            embed_jax=self._device_weights["model.embed_tokens"],
            num_blocks=int(self.mtp_num_blocks),
            page_size=int(self.mtp_draft_page_tokens),
            devices=(eng.devices if eng is not None else [self.device]),
            spmd_engine=eng,
            decode_buckets=(cg.decode_buckets if cg is not None else (1, 2, 4, 8)),
            prefill_buckets=(cg.prefill_token_buckets if cg is not None else (8, 16, 32, 64)),
            aot_enabled=(bool(cg.aot_dispatch) if cg is not None else True),
        )
        self._mtp_spmd_exec = ex
        self.mtp_proposer = ex
        self.mtp_head_weights = kind
        self.draft_kv = SimpleNamespace(layers=[ex.kv_pool], num_pages=int(self.mtp_num_blocks), page_size=int(self.mtp_draft_page_tokens))

    def _req_mtp(self, face: str) -> Any:
        if not self.mtp_enabled:
            raise KimiPendingError(f"[mtp_draft_pool] {face} disabled")
        pr = self._mtp_spmd_exec or self.mtp_proposer
        if pr is None:
            raise RuntimeError(f"{face} enabled but proposer not initialized")
        return pr

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._req_mtp("mtp_propose").propose_from_payload(inputs)

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._req_mtp("mtp_commit").commit_from_payload(inputs)

    def mtp_commit_and_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._req_mtp("mtp_commit_and_propose").commit_and_propose_from_payload(inputs)

    def mtp_round_dispatch(self, inputs: Dict[str, Any]) -> Any:
        return self._req_mtp("mtp_round_dispatch").round_dispatch(inputs)

    def init(self) -> None:
        if not self._plan_ready:
            self.init_plan()
        from rtp_llm.tpu.worker.quant import mxfp

        jax = require_worker_jax()
        self.device_index = int(self.config.get("device_index", 0) or 0)
        devices = order_tpu_ring_devices(spmd_mesh.select_worker_devices(jax.devices(), self.config), self.config)
        if not 0 <= self.device_index < len(devices):
            raise ValueError(f"device_index {self.device_index} out of range (visible={len(devices)})")
        self.device = devices[self.device_index]
        cfg = dict(self.config or {})
        self.parallel_plan = resolve_kimi_parallel_plan(self.kimi_config, cfg, visible_devices=len(devices))
        self.cuda_graph_config = resolve_cuda_graph_config(cfg)
        self.decode_buckets = list(self.cuda_graph_config.decode_buckets)
        self.prefill_token_buckets = list(self.cuda_graph_config.prefill_token_buckets)
        eng = init_spmd_sharding(self, devices)
        self.spmd_plan = eng.spmd_plan
        self.spmd_exec = eng._step_exec
        self.pools = KimiDevicePools(
            bind_pools(self.kimi_config, self.state_slots, self.mla_num_blocks, self.mla_page_tokens, gdn_layout=self.pool_gdn_layout),
            device=self.device,
        )
        eng.ensure_pools_sharded(self.pools)
        self._device_ready = True
        if has_shard_index(self.model_path):
            full_cfg = self._full_kimi_config if self._full_kimi_config is not None else self.kimi_config
            plan = layer_slice_plan(load_shard_refs(self.model_path), full_cfg, range(self.kimi_config.num_hidden_layers))
            self._device_weights = load_device_layers(
                self.model_path,
                self.kimi_config,
                plan,
                self.device,
                device_of=eng.sharding_for_key,
                quant_moe_fn=mxfp.load_quant_fn(eng, self.kimi_config),
            )
            self._weights_summary = dict(self._device_weights.summary(), layers=list(plan.layers), tensors=len(plan.names))
            self.weights_ready = True
            self._weights_ready = True
        if self._device_weights is not None or not self.mtp_enabled:
            self._init_mtp()
        arm_spmd_compile_cache(self, eng)

    def copy_state_slots(self, source_slot: int, target_slots: Sequence[int]) -> Dict[str, Any]:
        if self.pools is None:
            raise RuntimeError("KimiRunner.copy_state_slots requires initialized device pools")
        if type(target_slots) not in (list, tuple) or any(type(t) is not int for t in target_slots):
            raise ValueError(f"target_slots must be int sequence, got {target_slots!r}")
        targets = [int(t) for t in target_slots]
        for t in targets:
            self.pools.copy_state_slot(int(source_slot), t)
        return {"source_slot": int(source_slot), "target_slots": targets, "kda_layers": len(self.kimi_config.kda_layers)}

    def copy_blocks(self, sb: Any, tb: Any, layers: Any = None) -> Dict[str, Any]:
        if self.pools is None:
            return kv_copy_skipped_ack(self.name, self.kv_copy_skip_reason, sb)
        return self.pools.copy_latent_pages(sb, tb, layers)

    def free_blocks(self, bids: Any) -> Dict[str, Any]:
        if self.pools is None:
            return {"freed_blocks": 0, "completed": True}
        return self.pools.free_latent_pages(bids)

    def state(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {
            "plan_ready": bool(self._plan_ready),
            "weights_ready": bool(self.weights_ready),
            "mtp_enabled": bool(self.mtp_enabled),
            "pending": [p.as_dict() for p in PENDING],
        }
        if self.mtp_enabled:
            extra.update(
                {
                    "mtp_num_blocks": int(self.mtp_num_blocks),
                    "mtp_num_pages": int(self.mtp_num_blocks),
                    "mtp_num_layers": 1,
                    "mtp_page_tokens": int(self.mtp_draft_page_tokens),
                    "mtp_head_weights": self.mtp_head_weights,
                    "mtp_device_ready": self.mtp_proposer is not None,
                }
            )
        if self._weights_summary is not None:
            extra["weights"] = dict(self._weights_summary)
        if self.pools is not None:
            extra["device_pools"] = self.pools.summary()
        if self.kimi_config is not None:
            extra["config"] = self.kimi_config.summary()
            extra["memory"] = memory_summary(self.kimi_config)
            extra["pools"] = pools_state_panel(self)
        eng, pp = self._spmd_engine, self.parallel_plan
        if eng is not None and pp is not None:
            mc = pp.mode_cfg
            ep = max(int(mc.prefill_ep_size), int(mc.decode_ep_size))
            extra["parallel_mode"] = pp.summary()
            extra["whole_step_jit"] = {"enabled": bool(eng.cuda_graph_config.whole_step), "cache": whole_step_cache_stats()}
            extra["layer_compile"] = eng.layer_exec.stats()
            if pp.is_spmd:
                spmd_info: Dict[str, Any] = {
                    "spmd": True,
                    "tp_size": max(1, int(mc.decode_tp_size if mc.decode_tp_size > 1 else mc.prefill_tp_size)),
                }
                if mc.decode_dp_size > 1:
                    spmd_info["dp_size"] = int(mc.decode_dp_size)
                if mc.prefill_cp_size > 1:
                    spmd_info["cp_size"] = int(mc.prefill_cp_size)
                if ep > 1:
                    spmd_info["ep_size"] = ep
                extra.update(spmd_info)
            if eng._aot_dispatcher is not None:
                extra["aot_dispatch"] = eng._aot_dispatcher.stats()
            if self.cuda_graph_config is not None:
                extra["cuda_graph"] = {
                    "enable_cuda_graph": self.cuda_graph_config.enable_cuda_graph,
                    "decode_buckets": list(self.cuda_graph_config.decode_buckets),
                    "prefill_token_buckets": list(self.cuda_graph_config.prefill_token_buckets),
                }
        if self._compile_cache is not None:
            extra["jit_cache"] = self._compile_cache.stats()
        if self._mtp_spmd_exec is not None:
            extra["mtp_jit"] = self._mtp_spmd_exec.stats()
        return self.base_state_panel(extra)

    def _prep_step(self, inputs: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
        if not self._plan_ready:
            raise RuntimeError("KimiRunner.forward before init_plan()")
        inputs = resolve_kda_batch_inputs(self, inputs)
        batch_meta.validate_forward_batch(
            inputs, (batch_meta.PoolGeometry(page_tokens=self.mla_page_tokens, num_blocks=self.mla_num_blocks),), error=ValueError
        )
        release_clear_fresh_slots(self, inputs)
        if not self.weights_ready or self._device_weights is None:
            raise RuntimeError("Kimi SPMD forward awaits device weights")
        cu = inputs.get(INPUT_CU_SEQLENS)
        tot = int(cu[-1]) if cu else len(inputs.get(INPUT_TOKEN_IDS) or ())
        return inputs, SimpleNamespace(routes=self.routes, mode=str(inputs.get(INPUT_MODE, MODE_DECODE)), total_tokens=tot)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        inputs, plan = self._prep_step(inputs)
        resolver = None
        if self.token_substitutor is not None and self.token_substitutor.enabled:
            self.ensure_future_token_map(self._spmd_engine.replicated if self._spmd_engine is not None else self.device)
            if any(int(t) < 0 for t in inputs.get(INPUT_TOKEN_IDS) or ()):
                resolver = self.resolve_device_input_ids
        h_dev, aux_dev, meta = _spmd_device_fwd(
            self, inputs, plan.routes, plan.mode, {}, capture_aux=bool(inputs.get(INPUT_CAPTURE_AUX_HIDDEN, False)), token_resolver=resolver
        )
        n_rows = int(meta.get("total_tokens") or len(inputs[INPUT_TOKEN_IDS]))
        lt_idx = batch_meta.last_token_indices(inputs, n_rows)
        if lt_idx and len(lt_idx) < n_rows:
            sliced = fast_slice_last_tokens(self, h_dev, lt_idx, n_rows)
            h_dev = sliced if sliced is not None else batch_meta.maybe_slice_last_token_device(h_dev, inputs, total_rows=n_rows)
            meta = dict(meta, total_tokens=len(lt_idx), bucket_rows=len(lt_idx))
        if (
            plan.mode == MODE_DECODE
            and self.token_substitutor is not None
            and self.token_substitutor.enabled
            and self._device_weights is not None
            and "model.embed_tokens" in self._device_weights
            and len(inputs.get(INPUT_SEQ_LENS) or ()) > 0
        ):
            n_seq = len(inputs[INPUT_SEQ_LENS])
            rw = int(self.token_substitutor.layout.row_width)
            if self._spmd_engine is not None:
                emb_w = self._spmd_engine.shard_weights(self._device_weights, phase="decode")["model.embed_tokens"]
            else:
                emb_w = self._device_weights["model.embed_tokens"]
            self.update_future_map_greedy(
                h_dev,
                emb_w,
                inputs,
                n_seq,
                align_hidden=False,
                update_fn=lambda sl_in, nt_in: self.update_device_future_map(
                    sl_in, _jax_triad()[1].broadcast_to(nt_in[:, None], (n_seq, rw)) if rw > 1 else nt_in
                ),
            )
        return h_dev, aux_dev, meta

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.async_enabled:
            if not self._plan_ready:
                raise RuntimeError("KimiRunner.forward before init_plan()")
            return self._forward_via_chain(resolve_kda_batch_inputs(self, inputs))
        inputs, plan = self._prep_step(inputs)
        return run_spmd_numeric_forward(self, inputs, plan, {}, max(1, spmd_tp_size(self.config)))


def runner_factory(config: Dict[str, Any]) -> KimiRunner:
    return KimiRunner(config)
