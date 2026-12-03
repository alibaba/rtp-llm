# -*- coding: utf-8 -*-
"""Memory-minimal per-field scan/layer weight builder and JAX buffer release helpers for Qwen3.8 prefill."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.weights import spec_bind as sbind
from rtp_llm.tpu.worker.weights.peer_clone import SpmdScanWeightsPack

from .batch_types import _np

_STACK_FIELDS: Tuple[str, ...] = (
    "c_stack",
    "g_stack",
    "q_stack",
    "p_stack",
    "fp8_c_stack",
    "fp8_g_stack",
    "fp8_q_stack",
)


def delete_jax_arrays(arrays: Iterable[Any]) -> None:
    """Eagerly release live JAX device buffers while ignoring NumPy arrays and already-deleted buffers."""
    np = _np()
    for arr in arrays:
        if arr is None or type(arr) is np.ndarray or "delete" not in dir(arr):
            continue
        if "is_deleted" not in dir(arr) or not arr.is_deleted():
            arr.delete()


def clear_scan_pack_heavy_stacks(sc: SpmdScanWeightsPack, *, delete_arrays: bool = False) -> None:
    """Drop heavy per-layer weight stacks on ``sc`` while keeping specs, rebuilders, and mixer metadata."""
    protect: set[int] = {id(x) for x in sc.m_flat if x is not None}
    if sc.embed_bf16 is not None:
        protect.add(id(sc.embed_bf16))
    victims: List[Any] = []
    if delete_arrays:
        for attr in _STACK_FIELDS:
            for arr in (sc.c_stack if attr == "c_stack" else (
                sc.g_stack if attr == "g_stack" else (
                    sc.q_stack if attr == "q_stack" else (
                        sc.p_stack if attr == "p_stack" else (
                            sc.fp8_c_stack if attr == "fp8_c_stack" else (
                                sc.fp8_g_stack if attr == "fp8_g_stack" else sc.fp8_q_stack
                            )
                        )
                    )
                )
            )):
                if arr is not None and id(arr) not in protect:
                    victims.append(arr)
    sc.c_stack = ()
    sc.g_stack = ()
    sc.q_stack = ()
    sc.p_stack = ()
    sc.fp8_c_stack = ()
    sc.fp8_g_stack = ()
    sc.fp8_q_stack = ()
    if delete_arrays and victims:
        delete_jax_arrays(victims)


def _strip_layer_axis(sp: Any, P: Any) -> Any:
    tup = tuple(sp)
    return P(*tup[1:]) if len(tup) > 1 else P()


def _arr_nbytes(arr: Any) -> int:
    if "nbytes" in dir(arr):
        return int(arr.nbytes)
    return 0


def _arithmetic_slice(indices: Sequence[int]) -> Optional[Tuple[int, int, int]]:
    k = len(indices)
    if k == 0:
        return None
    if k == 1:
        s0 = int(indices[0])
        return (s0, s0 + 1, 1) if s0 >= 0 else None
    s0 = int(indices[0])
    step = int(indices[1]) - s0
    if step <= 0 or s0 < 0:
        return None
    for pos in range(2, k):
        if int(indices[pos]) != s0 + pos * step:
            return None
    return s0, s0 + k * step, step


def _slice_single_layer(
    arr: Any,
    slot_idx: int,
    per_layer_sp: Any,
    mesh: Any,
    jax: Any,
    jit_cache: Dict[Any, Callable[[Any], Any]],
) -> Any:
    sh = jax.sharding.NamedSharding(mesh, per_layer_sp)
    key = ("s1", tuple(arr.shape), str(arr.dtype), repr(sh.spec), int(slot_idx))
    fn = jit_cache[key] if key in jit_cache else None
    if fn is None:
        idx_i = int(slot_idx)
        fn = jit_cache[key] = jax.jit(lambda a, _i=idx_i: a[_i], out_shardings=sh)
    return fn(arr)


def _slice_scan_axis(
    arr: Any,
    indices: Sequence[int],
    scan_sp: Any,
    mesh: Any,
    jax: Any,
    jnp: Any,
    jit_cache: Dict[Any, Callable[[Any], Any]],
) -> Any:
    sh = jax.sharding.NamedSharding(mesh, scan_sp)
    arith = _arithmetic_slice(indices)
    if arith is not None:
        lo, hi, step = arith
        key = ("sr", tuple(arr.shape), str(arr.dtype), repr(sh.spec), lo, hi, step)
        fn = jit_cache[key] if key in jit_cache else None
        if fn is None:
            fn = jit_cache[key] = jax.jit(lambda a, _lo=lo, _hi=hi, _st=step: a[_lo:_hi:_st], out_shardings=sh)
        return fn(arr)
    ix_tup = tuple(int(v) for v in indices)
    key = ("si", tuple(arr.shape), str(arr.dtype), repr(sh.spec), ix_tup)
    fn = jit_cache[key] if key in jit_cache else None
    if fn is None:
        ix_d = jax.device_put(jnp.asarray(ix_tup, dtype=jnp.int32))
        fn = jit_cache[key] = jax.jit(lambda a, _ix=ix_d: a[_ix], out_shardings=sh)
    return fn(arr)


def build_prefill_layer_and_scan_weights(
    sc: SpmdScanWeightsPack,
    head_groups: Sequence[Any],
    scan_groups: Sequence[Any],
    tail_groups: Sequence[Any],
    *,
    mesh: Any,
    P: Any,
    jax: Any,
    jnp: Any,
    drop_scan_stacks: bool = False,
    keep_scanned_layer_w: bool = False,
) -> Tuple[Tuple[Tuple[Any, ...], ...], Tuple[Tuple[Any, ...], ...], Any, Tuple[Any, ...]]:
    """Slice unrolled head/tail layers and build ``_scan_w`` leaf-by-leaf directly from ``sc``.

    Processes one stacked weight tensor at a time (largest first) and, when ``drop_scan_stacks=True``,
    eagerly deletes each consumed source JAX buffer before allocating the next tensor, avoiding
    simultaneous 3x-4x HBM duplication across 48 layers.
    """
    is_gdn = tuple(bool(x) for x in sc.is_gdn)
    has_ple = tuple(bool(x) for x in sc.has_ple)
    g_sl = tuple(int(x) for x in sc.g_slots)
    q_sl = tuple(int(x) for x in sc.q_slots)
    p_sl = tuple(int(x) for x in sc.p_slots)
    num_layers = len(is_gdn)

    c_sp = tuple(_strip_layer_axis(s, P) for s in sc.c_specs)
    g_sp = tuple(_strip_layer_axis(s, P) for s in sc.g_specs)
    q_sp = tuple(_strip_layer_axis(s, P) for s in sc.q_specs)
    p_sp = tuple(_strip_layer_axis(s, P) for s in sc.p_specs)
    f8c_sp = tuple(_strip_layer_axis(s, P) for s in sc.fp8_c_specs)
    f8g_sp = tuple(_strip_layer_axis(s, P) for s in sc.fp8_g_specs)
    f8q_sp = tuple(_strip_layer_axis(s, P) for s in sc.fp8_q_specs)

    lsp_all: List[Tuple[Any, ...]] = []
    for idx in range(num_layers):
        wa_sp, wf8a_sp = (g_sp, f8g_sp) if is_gdn[idx] else (q_sp, f8q_sp)
        wp_sp = p_sp if has_ple[idx] else ()
        lsp_all.append((c_sp, wa_sp, wp_sp, f8c_sp, wf8a_sp))
    layer_w_specs = tuple(lsp_all)

    if scan_groups:
        base_sp = tuple(layer_w_specs[i] for i in scan_groups[0].layer_indices)
        scan_w_specs = jax.tree_util.tree_map(
            lambda sp: P(None, *tuple(sp)),
            base_sp,
            is_leaf=lambda x: type(x) is type(P()),
        )
        m_group = len(scan_groups[0].layer_indices)
    else:
        scan_w_specs = ()
        m_group = 0

    if keep_scanned_layer_w or not scan_groups:
        keep_layers = list(range(num_layers))
    else:
        keep_layers = sorted({int(i) for g in (*head_groups, *tail_groups) for i in g.layer_indices})
    keep_set = set(keep_layers)

    keep_c: Dict[int, List[Any]] = {i: [None] * len(sc.c_stack) for i in keep_layers}
    keep_f8c: Dict[int, List[Any]] = {i: [None] * len(sc.fp8_c_stack) for i in keep_layers}
    keep_a: Dict[int, List[Any]] = {
        i: [None] * (len(sc.g_stack) if is_gdn[i] else len(sc.q_stack)) for i in keep_layers
    }
    keep_f8a: Dict[int, List[Any]] = {
        i: [None] * (len(sc.fp8_g_stack) if is_gdn[i] else len(sc.fp8_q_stack)) for i in keep_layers
    }
    keep_p: Dict[int, List[Any]] = {i: [None] * len(sc.p_stack) for i in keep_layers if has_ple[i]}

    scan_c: List[List[Any]] = [[None] * len(sc.c_stack) for _ in range(m_group)]
    scan_f8c: List[List[Any]] = [[None] * len(sc.fp8_c_stack) for _ in range(m_group)]
    scan_a: List[List[Any]] = []
    scan_f8a: List[List[Any]] = []
    scan_p: List[List[Any]] = []
    scan_j_gdn: List[bool] = []
    scan_j_ple: List[bool] = []
    scan_c_ix: List[Tuple[int, ...]] = []
    scan_a_ix: List[Tuple[int, ...]] = []
    scan_p_ix: List[Tuple[int, ...]] = []
    for j in range(m_group):
        l0 = int(scan_groups[0].layer_indices[j])
        jg, jp = is_gdn[l0], has_ple[l0]
        scan_j_gdn.append(jg)
        scan_j_ple.append(jp)
        scan_a.append([None] * (len(sc.g_stack) if jg else len(sc.q_stack)))
        scan_f8a.append([None] * (len(sc.fp8_g_stack) if jg else len(sc.fp8_q_stack)))
        scan_p.append([None] * (len(sc.p_stack) if jp else 0))
        scan_c_ix.append(tuple(int(g.layer_indices[j]) for g in scan_groups))
        scan_a_ix.append(tuple((g_sl if jg else q_sl)[int(g.layer_indices[j])] for g in scan_groups))
        scan_p_ix.append(tuple(p_sl[int(g.layer_indices[j])] for g in scan_groups) if jp else ())

    tasks: List[Tuple[int, str, int, Any, Any]] = []
    ref_counts: Dict[int, int] = {}
    protect: set[int] = {id(x) for x in sc.m_flat if x is not None}
    if sc.embed_bf16 is not None:
        protect.add(id(sc.embed_bf16))

    for kind, stack_tup, sp_tup in (
        ("c", sc.c_stack, c_sp),
        ("f8c", sc.fp8_c_stack, f8c_sp),
        ("g", sc.g_stack, g_sp),
        ("f8g", sc.fp8_g_stack, f8g_sp),
        ("q", sc.q_stack, q_sp),
        ("f8q", sc.fp8_q_stack, f8q_sp),
        ("p", sc.p_stack, p_sp),
    ):
        for f_idx, (arr, sp) in enumerate(zip(stack_tup, sp_tup)):
            aid = id(arr)
            ref_counts[aid] = (ref_counts[aid] if aid in ref_counts else 0) + 1
            tasks.append((-_arr_nbytes(arr), kind, f_idx, arr, sp))
    tasks.sort(key=lambda t: (t[0], t[1], t[2]))

    jit_cache: Dict[Any, Callable[[Any], Any]] = {}
    all_produced: List[Any] = []
    to_delete: List[Any] = []
    for _, kind, f_idx, arr, per_sp in tasks:
        scan_sp = P(None, *tuple(per_sp))
        if kind in ("c", "f8c"):
            k_dst = keep_c if kind == "c" else keep_f8c
            s_dst = scan_c if kind == "c" else scan_f8c
            for idx in keep_layers:
                sl_a = _slice_single_layer(arr, idx, per_sp, mesh, jax, jit_cache)
                k_dst[idx][f_idx] = sl_a
                all_produced.append(sl_a)
            for j in range(m_group):
                sc_a = _slice_scan_axis(arr, scan_c_ix[j], scan_sp, mesh, jax, jnp, jit_cache)
                s_dst[j][f_idx] = sc_a
                all_produced.append(sc_a)
        elif kind in ("g", "f8g", "q", "f8q"):
            want_gdn = kind in ("g", "f8g")
            k_dst = keep_a if kind in ("g", "q") else keep_f8a
            s_dst = scan_a if kind in ("g", "q") else scan_f8a
            sl_map = g_sl if want_gdn else q_sl
            for idx in keep_layers:
                if is_gdn[idx] == want_gdn:
                    sl_a = _slice_single_layer(arr, sl_map[idx], per_sp, mesh, jax, jit_cache)
                    k_dst[idx][f_idx] = sl_a
                    all_produced.append(sl_a)
            for j in range(m_group):
                if scan_j_gdn[j] == want_gdn:
                    sc_a = _slice_scan_axis(arr, scan_a_ix[j], scan_sp, mesh, jax, jnp, jit_cache)
                    s_dst[j][f_idx] = sc_a
                    all_produced.append(sc_a)
        elif kind == "p":
            for idx in keep_layers:
                if has_ple[idx]:
                    sl_a = _slice_single_layer(arr, p_sl[idx], per_sp, mesh, jax, jit_cache)
                    keep_p[idx][f_idx] = sl_a
                    all_produced.append(sl_a)
            for j in range(m_group):
                if scan_j_ple[j]:
                    sc_a = _slice_scan_axis(arr, scan_p_ix[j], scan_sp, mesh, jax, jnp, jit_cache)
                    scan_p[j][f_idx] = sc_a
                    all_produced.append(sc_a)
        aid = id(arr)
        rem = ref_counts[aid] - 1
        ref_counts[aid] = rem
        if drop_scan_stacks and rem == 0 and aid not in protect:
            to_delete.append(arr)

    if all_produced:
        sbind.block_ready_tree(all_produced)
    if drop_scan_stacks and to_delete:
        delete_jax_arrays(to_delete)

    if drop_scan_stacks:
        clear_scan_pack_heavy_stacks(sc, delete_arrays=False)

    layer_w = tuple(
        (
            tuple(keep_c[idx]),
            tuple(keep_a[idx]),
            tuple(keep_p[idx]) if has_ple[idx] else (),
            tuple(keep_f8c[idx]),
            tuple(keep_f8a[idx]),
        )
        if idx in keep_set
        else ()
        for idx in range(num_layers)
    )
    scan_w: Any = (
        tuple(
            (
                tuple(scan_c[j]),
                tuple(scan_a[j]),
                tuple(scan_p[j]) if scan_j_ple[j] else (),
                tuple(scan_f8c[j]),
                tuple(scan_f8a[j]),
            )
            for j in range(m_group)
        )
        if scan_groups
        else None
    )
    return layer_w, layer_w_specs, scan_w, scan_w_specs


def split_longest_scan_groups(
    layer_groups: Sequence[Any],
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...], Tuple[Any, ...]]:
    """Split ``layer_groups`` into ``(head_groups, scan_groups, tail_groups)`` around longest hybrid cycle."""
    n_g, best_lo, best_hi, gi = len(layer_groups), 0, 0, 0
    while gi < n_g:
        if layer_groups[gi].is_hybrid_cycle:
            gj = gi + 1
            while gj < n_g and layer_groups[gj].is_hybrid_cycle and layer_groups[gj].sig == layer_groups[gi].sig:
                gj += 1
            if (gj - gi) > (best_hi - best_lo):
                best_lo, best_hi = gi, gj
            gi = gj
        else:
            gi += 1
    tup = tuple(layer_groups)
    if (best_hi - best_lo) >= 2:
        return tup[:best_lo], tup[best_lo:best_hi], tup[best_hi:]
    return tup, (), ()


__all__ = [
    "build_prefill_layer_and_scan_weights",
    "clear_scan_pack_heavy_stacks",
    "delete_jax_arrays",
    "split_longest_scan_groups",
]
