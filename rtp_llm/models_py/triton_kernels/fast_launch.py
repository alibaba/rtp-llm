"""Low-overhead steady-state launcher for warmed-up Triton ``JITFunction`` kernels.

On warmed CUDA kernels (no compile miss, no CUDA graph capture, no debug hooks,
no TMA tensor descriptors or scratch allocations), calls Triton's C driver
launch entrypoint directly via a specialized per-specialization MRU closure
indexed in ``_FAST_FN_BY_ID``. Any cache miss, cache clear, CUDA graph
capture, special argument type, scratch allocation, or runtime/debug hook falls
back to standard ``jit_fn[grid](*args, **kwargs)``.
"""

from __future__ import annotations

import contextvars
import weakref
from typing import Any, Callable, Dict, Optional, Tuple

_CAPTURING_HINT: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "rtp_fast_launch_capturing_hint", default=None
)

_RUNTIME_INITIALIZED = _HAS_SHARED_DRIVER_LAUNCH = False
_TORCH_TENSOR_CLS = _TORCH_CUDA = _JIT_FUNCTION_CLS = _HOOK_CHAIN_CLS = None
_KNOBS_RT = _KNOBS_COMP = _C_LAUNCH = _GET_DEVICE = _GET_STREAM = None

# Weakref-evicted registries keyed by ``id(jit_fn)`` so hot lookups avoid both
# mutating ``JITFunction`` attributes and acquiring ``JITCallable._hash_lock``.
_FAST_FN_BY_ID: Dict[int, Callable[..., Any]] = {}
_FAST_STATE_BY_ID: Dict[int, list[Dict[Any, Any]]] = {}
_FINALIZERS_BY_ID: Dict[int, weakref.finalize] = {}

# Triton CUDA kernel launch kwargs valid as launch options (sync with CUDAOptions).
_KNOWN_LAUNCH_OPTIONS = frozenset(
    "num_warps num_ctas num_stages num_buffers_warp_spec num_consumer_groups "
    "reg_dec_producer reg_inc_consumer maxnreg enable_fp_fusion backend_compile_args "
    "extern_libs debug sanitize_overflow instrumentation_mode launch_cooperative_grid "
    "launch_pdl supported_fp8_dtypes deprecated_fp8_dot_operand_dtypes "
    "default_dot_input_precision allowed_dot_input_precisions "
    "max_num_imprecise_acc_default ftz".split()
)

# Shared integer specialization width buckets: (lo, hi, MRU guard expr template).
_INT_WIDTH_RANGES: Tuple[Tuple[int, int, str], ...] = (
    (-2147483648, 2147483647, "-2147483648 <= {v} <= 2147483647"),
    (2147483648, 4294967295, "2147483648 <= {v} <= 4294967295"),
    (
        -9223372036854775808,
        9223372036854775807,
        "(-9223372036854775808 <= {v} < -2147483648 or 4294967295 < {v} <= 9223372036854775807)",
    ),
    (
        9223372036854775808,
        18446744073709551615,
        "9223372036854775808 <= {v} <= 18446744073709551615",
    ),
)


def _init_runtime() -> bool:
    global _RUNTIME_INITIALIZED, _TORCH_TENSOR_CLS, _TORCH_CUDA, _JIT_FUNCTION_CLS
    global _HOOK_CHAIN_CLS, _KNOBS_RT, _KNOBS_COMP, _C_LAUNCH
    global _HAS_SHARED_DRIVER_LAUNCH, _GET_DEVICE, _GET_STREAM

    if _RUNTIME_INITIALIZED:
        return True
    try:
        import torch
        from triton import knobs
        from triton.runtime.driver import driver
        from triton.runtime.jit import JITFunction

        if torch.version.hip is not None:
            return False
        active = driver.active
        if active.get_current_target().backend != "cuda":
            return False
        try:
            c_launch = active.utils.launch
        except AttributeError:
            c_launch = None
        try:
            from triton.knobs import HookChain
        except ImportError:
            HookChain = None
        _GET_DEVICE, _GET_STREAM = active.get_current_device, active.get_current_stream
    except Exception:
        return False

    _TORCH_TENSOR_CLS, _TORCH_CUDA = torch.Tensor, torch.cuda
    _JIT_FUNCTION_CLS, _HOOK_CHAIN_CLS = JITFunction, HookChain
    _KNOBS_RT, _KNOBS_COMP = knobs.runtime, knobs.compilation
    _C_LAUNCH, _HAS_SHARED_DRIVER_LAUNCH = c_launch, c_launch is not None
    _RUNTIME_INITIALIZED = True
    return True


def is_cuda_stream_capturing() -> bool:
    """Return whether CUDA stream capture is active, honoring ``fast_launch_capture_scope``."""
    hint = _CAPTURING_HINT.get()
    if hint is not None:
        return hint
    cuda_mod = _TORCH_CUDA
    if cuda_mod is None:
        import torch

        cuda_mod = torch.cuda
    return bool(cuda_mod.is_available() and cuda_mod.is_current_stream_capturing())


class _FastLaunchCaptureScope:
    """Reusable context manager setting ``_CAPTURING_HINT`` across sequential or nested regions."""

    __slots__ = ("_capturing", "_tokens")

    def __init__(self, capturing: Optional[bool]) -> None:
        self._capturing = capturing
        self._tokens: list[contextvars.Token[Optional[bool]]] = []

    def __enter__(self) -> None:
        self._tokens.append(_CAPTURING_HINT.set(self._capturing))

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> bool:
        _CAPTURING_HINT.reset(self._tokens.pop())
        return False


def fast_launch_capture_scope(capturing: Optional[bool]) -> _FastLaunchCaptureScope:
    """Scoped hint telling ``fast_launch`` / ``is_cuda_stream_capturing`` whether capture is active."""
    return _FastLaunchCaptureScope(capturing)


def _evict_fn_id(fn_id: int, *, detach: bool = False) -> None:
    _FAST_FN_BY_ID.pop(fn_id, None)
    _FAST_STATE_BY_ID.pop(fn_id, None)
    fin = _FINALIZERS_BY_ID.pop(fn_id, None)
    if detach and fin is not None:
        fin.detach()


def get_fast_fn(jit_fn: Any) -> Optional[Callable[..., Any]]:
    """Return the active compiled MRU fast launcher for ``jit_fn``, if any."""
    k = id(jit_fn)
    return _FAST_FN_BY_ID[k] if k in _FAST_FN_BY_ID else None


def get_fast_launch_entries(jit_fn: Any, device: int) -> Dict[Any, Any]:
    """Return the cached specialization map for ``jit_fn`` on ``device``."""
    k = id(jit_fn)
    fl = _FAST_STATE_BY_ID[k] if k in _FAST_STATE_BY_ID else None
    bucket = fl[1][device] if (fl is not None and device in fl[1]) else None
    return {} if bucket is None else bucket[1]


def _clear_fast_launch_cache(jit_fn: Optional[Any] = None) -> None:
    """Clear compiled fast-launch dispatch state for ``jit_fn``."""
    if jit_fn is not None:
        _evict_fn_id(id(jit_fn), detach=True)


def _has_hooks_or_debug(jit_fn: Any) -> bool:
    rt = _KNOBS_RT
    if (
        jit_fn.debug
        or jit_fn.pre_run_hooks
        or jit_fn.used_global_vals
        or jit_fn.launch_metadata is not None
        or rt.debug
        or _KNOBS_COMP.instrumentation_mode
    ):
        return True
    for h in (rt.add_stages_inspection_hook, rt.launch_enter_hook, rt.launch_exit_hook):
        if h is not None and (
            h.calls if _HOOK_CHAIN_CLS is not None and type(h) is _HOOK_CHAIN_CLS else h
        ):
            return True
    return False


def _build_call_plan(
    jit_fn: Any, n_pos: int, kw_names: Tuple[str, ...]
) -> Optional[Tuple[Any, ...]]:
    params = jit_fn.params
    if n_pos > len(params):
        return None
    by_name = {p.name: p for p in params}
    slots: list[Optional[Tuple[str, Any]]] = [("pos", i) for i in range(n_pos)] + [
        None
    ] * (len(params) - n_pos)
    option_kws: list[str] = []
    for k in kw_names:
        p = by_name[k] if k in by_name else None
        if p is not None:
            if slots[p.num] is not None:
                return None
            slots[p.num] = ("kw", k)
        elif k in _KNOWN_LAUNCH_OPTIONS and k not in (
            "debug",
            "instrumentation_mode",
            "extern_libs",
        ):
            option_kws.append(k)
        else:
            return None

    specs = []
    for i, src in enumerate(slots):
        p = params[i]
        if src is None:
            if not p.has_default:
                return None
            src, dval = ("default", i), p.default
        else:
            dval = None
        specs.append(
            (
                p.name,
                src[0],
                src[1],
                dval,
                p.is_constexpr,
                p.do_not_specialize,
                p.do_not_specialize_on_alignment,
            )
        )
    option_kws.sort()
    return (n_pos, kw_names, tuple(option_kws), tuple(specs))


def _compile_mru_fast_closure(
    jit_fn: Any,
    plan: Tuple[Any, ...],
    device: int,
    dev_entry: Any,
    triton_cache: Any,
    record: Tuple[Any, ...],
    cache_key: Tuple[Any, ...],
) -> Optional[Callable[..., Any]]:
    n_pos, kw_names, option_kws, specs = plan
    is_shared, fn_h, coop, pdl, pmeta, ann, sig, ck, c_launch = record
    ns: Dict[str, Any] = {
        "_cap_get": _CAPTURING_HINT.get,
        "_cuda_mod": _TORCH_CUDA,
        "_rt": _KNOBS_RT,
        "_comp": _KNOBS_COMP,
        "_dev_caches": jit_fn.device_caches,
        "_m_dev": device,
        "_m_dev_entry": dev_entry,
        "_m_tc": triton_cache,
        "_get_dev": _GET_DEVICE,
        "_get_stream": _GET_STREAM,
        "_c_launch": c_launch,
        "_m_fn": fn_h,
        "_m_coop": coop,
        "_m_pdl": pdl,
        "_m_pmeta": pmeta,
        "_m_ann": ann,
        "_m_sig": sig,
        "_m_ck": ck,
        "_fallback": _fast_launch_slow,
        "_Tensor": _TORCH_TENSOR_CLS,
        "_HookChain": _HOOK_CHAIN_CLS,
    }

    bind_lines: list[str] = []
    if n_pos == 1:
        bind_lines.append(
            "    (v0,) = args"
            if specs[0][1] == "pos" and specs[0][2] == 0
            else "    (p0,) = args"
        )
    elif n_pos > 1:
        bind_lines.append(f"    {', '.join(f'p{j}' for j in range(n_pos))} = args")
    for i, (_, kind, ref, dval, _, _, _) in enumerate(specs):
        if kind == "pos":
            if not (n_pos == 1 and i == 0):
                bind_lines.append(f"    v{i} = p{ref}")
        elif kind == "kw":
            bind_lines.append(f"    v{i} = kwargs[{ref!r}]")
        else:
            ns[f"_d{i}"] = dval
            bind_lines.append(f"    v{i} = _d{i}")
    bind_lines.extend(f"    o{oi} = kwargs[{ok!r}]" for oi, ok in enumerate(option_kws))

    fb = "return _fallback(jit_fn, grid, args, kwargs)"
    check_lines: list[str] = []
    arg_exprs: list[str] = []

    for i, (_, _, _, _, is_ce, dns, dns_oa) in enumerate(specs):
        v, entry = f"v{i}", cache_key[i]
        if is_ce:
            ns[f"_ct{i}"], ns[f"_cv{i}"] = entry
            check_lines.append(
                f"    if {v} is not _cv{i} and (type({v}) is not _ct{i} or {v} != _cv{i}): {fb}"
            )
            arg_exprs.append(v)
        elif entry is None:
            check_lines.append(f"    if {v} is not None: {fb}")
            arg_exprs.append("None")
        elif entry is bool or entry is float:
            tname = "bool" if entry is bool else "float"
            check_lines.append(f"    if type({v}) is not {tname}: {fb}")
            arg_exprs.append(v)
        elif type(entry) is tuple and entry[0] is int:
            width, align_tag = entry[1] >> 2, entry[1] & 3
            if align_tag == 1:
                check_lines.append(f"    if type({v}) is not int or {v} != 1: {fb}")
            else:
                if not 0 <= width < len(_INT_WIDTH_RANGES):
                    return None
                w_cond = _INT_WIDTH_RANGES[width][2].format(v=v)
                extra = (
                    ""
                    if dns
                    else (
                        f" or {v} == 1"
                        if dns_oa
                        else (
                            f" or ({v} & 15)"
                            if align_tag == 2
                            else f" or {v} == 1 or not ({v} & 15)"
                        )
                    )
                )
                check_lines.append(
                    f"    if type({v}) is not int or not ({w_cond}){extra}: {fb}"
                )
            arg_exprs.append(v)
        else:
            dt, al = entry if type(entry) is tuple else (entry, None)
            ns[f"_dt{i}"] = dt
            check_lines.append(
                f"    if type({v}) is not _Tensor or not {v}.is_cuda or {v}.dtype is not _dt{i}: {fb}"
            )
            check_lines.append(f"    _a{i} = {v}.data_ptr()")
            if al is True:
                check_lines.append(f"    if _a{i} & 15: {fb}")
            elif al is False:
                check_lines.append(f"    if not (_a{i} & 15): {fb}")
            arg_exprs.append(f"_a{i}")

    for oi in range(len(option_kws)):
        ns[f"_okt{oi}"], ns[f"_okv{oi}"] = cache_key[len(specs) + oi]
        check_lines.append(
            f"    if o{oi} is not _okv{oi} and (type(o{oi}) is not _okt{oi} or o{oi} != _okv{oi}): {fb}"
        )

    meta_expr = "{" + ", ".join(f"{s[0]!r}: v{i}" for i, s in enumerate(specs)) + "}"
    lines = [
        f"def _mru_fast(jit_fn, grid, args, kwargs, {', '.join(f'{k}={k}' for k in ns)}):",
        "    _cap = _cap_get()",
        f"    if _cap or (_cap is None and _cuda_mod.is_current_stream_capturing()): {fb}",
        "    _h0, _h1, _h2 = _rt.add_stages_inspection_hook, _rt.launch_enter_hook, _rt.launch_exit_hook",
        "    if (jit_fn.debug or jit_fn.pre_run_hooks or jit_fn.used_global_vals"
        " or jit_fn.launch_metadata is not None or _rt.debug"
        " or (_h0 is not None and (_h0.calls if type(_h0) is _HookChain else _h0))"
        " or (_h1 is not None and (_h1.calls if type(_h1) is _HookChain else _h1))"
        " or (_h2 is not None and (_h2.calls if type(_h2) is _HookChain else _h2))"
        f" or _comp.instrumentation_mode): {fb}",
        f"    if len(args) != {n_pos} or len(kwargs) != {len(kw_names)}: {fb}",
        "    _dev = _get_dev()",
        f"    if _dev != _m_dev or (_dev_caches[_dev] if _dev in _dev_caches else None) is not _m_dev_entry or not _m_tc: {fb}",
    ]
    if option_kws or any(s[1] == "kw" for s in specs):
        lines += [
            "    try:",
            *("    " + ln for ln in bind_lines),
            f"    except KeyError: {fb}",
        ]
    else:
        lines.extend(bind_lines)
    lines.extend(check_lines)
    lines.extend(
        [
            "    _gt = type(grid)",
            "    if _gt is tuple or _gt is list: _g = grid",
            f"    elif callable(grid): _g = grid({meta_expr})",
            f"    else: {fb}",
            "    _gn = len(_g)",
            "    if _gn == 1: _g0, _g1, _g2 = _g[0], 1, 1",
            "    elif _gn == 2: _g0, _g1 = _g; _g2 = 1",
            "    elif _gn == 3: _g0, _g1, _g2 = _g",
            f"    else: {fb}",
            "    if _g0 <= 0 or _g1 <= 0 or _g2 <= 0:",
            "        if _g0 >= 0 and _g1 >= 0 and _g2 >= 0: return _m_ck",
            f"        {fb}",
        ]
    )
    if is_shared:
        atup = (
            f"({arg_exprs[0]},)" if len(arg_exprs) == 1 else f"({', '.join(arg_exprs)})"
        )
        lines.append(
            "    _c_launch(_g0, _g1, _g2, _get_stream(_m_dev), _m_fn, _m_coop, _m_pdl,"
            f" _m_pmeta, None, None, None, None, None, _m_ann, _m_sig, {atup})"
        )
    else:
        tail = f", {', '.join(arg_exprs)}" if arg_exprs else ""
        lines.append(
            "    _c_launch(_g0, _g1, _g2, _get_stream(_m_dev), _m_fn, _m_coop, _m_pdl,"
            f" None, None, _m_pmeta, None, None, None{tail})"
        )
    lines.append("    return _m_ck")
    exec("\n".join(lines), ns)
    return ns["_mru_fast"]


def _extract_launch_record(jit_fn: Any, ck: Any) -> Optional[Tuple[Any, ...]]:
    try:
        launcher, fn_h, sig, c_launch = (
            ck._run,
            ck.function,
            ck.src.signature,
            ck._run.launch,
        )
    except AttributeError:
        return None
    if (
        launcher is None
        or fn_h is None
        or not callable(c_launch)
        or sig is None
        or len(sig) != len(jit_fn.params)
        or any(type(s) is str and s.startswith("tensordesc") for s in sig.values())
    ):
        return None
    try:
        if ck.metadata.tensordesc_meta:
            return None
    except AttributeError:
        pass
    try:
        if launcher.gsan_enabled:
            return None
    except AttributeError:
        pass
    if launcher.global_scratch_size != 0 or launcher.profile_scratch_size != 0:
        return None
    try:
        ann, ksig, is_shared = launcher.arg_annotations, launcher.kernel_signature, True
    except AttributeError:
        ann, ksig, is_shared = None, None, False
    if is_shared and (not _HAS_SHARED_DRIVER_LAUNCH or c_launch is not _C_LAUNCH):
        return None
    return (
        is_shared,
        fn_h,
        launcher.launch_cooperative_grid,
        launcher.launch_pdl,
        ck.packed_metadata,
        ann,
        ksig,
        ck,
        c_launch,
    )


def _fallback_record(
    jit_fn: Any,
    grid: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    device: int,
    cache_key: Any,
    entries: Dict[int, Tuple[Any, Dict[Any, Any]]],
) -> Any:
    ck = jit_fn[grid](*args, **kwargs)
    _FAST_FN_BY_ID.pop(id(jit_fn), None)
    if ck is None or cache_key is None:
        return ck
    dc = jit_fn.device_caches
    dev_entry = dc[device] if device in dc else None
    if dev_entry is None or not dev_entry[0]:
        return ck
    record = _extract_launch_record(jit_fn, ck)
    if record is None:
        return ck
    triton_cache = dev_entry[0]
    dev_bucket = entries[device] if device in entries else None
    if dev_bucket is None or dev_bucket[0] is not triton_cache:
        cache_map: Dict[Any, Any] = {}
        entries[device] = (triton_cache, cache_map)
    else:
        cache_map = dev_bucket[1]
    cache_map[cache_key] = [record, 1, {}]
    return ck


def _dispatch_bound_slow(
    jit_fn: Any,
    grid: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    plan: Tuple[Any, ...],
    entries: Dict[int, Any],
) -> Any:
    n_pos, kw_names, option_kws, specs = plan
    Tensor = _TORCH_TENSOR_CLS
    vals = [
        args[ref] if k == "pos" else (kwargs[ref] if k == "kw" else dv)
        for _, k, ref, dv, _, _, _ in specs
    ]
    key_items: list[Any] = []
    kernel_args: list[Any] = []

    for val, (_, _, _, _, is_ce, dns, dns_oa) in zip(vals, specs):
        if is_ce:
            kernel_args.append(val)
            key_items.append((type(val), val))
            continue
        t = type(val)
        if t is Tensor:
            if not val.is_cuda:
                return jit_fn[grid](*args, **kwargs)
            ptr, dt = val.data_ptr(), val.dtype
            kernel_args.append(ptr)
            key_items.append(dt if (dns or dns_oa) else (dt, (ptr & 15) == 0))
        elif t is int:
            w = next(
                (
                    i
                    for i, (lo, hi, _) in enumerate(_INT_WIDTH_RANGES)
                    if lo <= val <= hi
                ),
                -1,
            )
            if w < 0:
                return jit_fn[grid](*args, **kwargs)
            at = 0 if dns else (1 if val == 1 else (3 if dns_oa or (val & 15) else 2))
            kernel_args.append(val)
            key_items.append((int, (w << 2) | at))
        elif val is None or t is bool or t is float:
            kernel_args.append(val)
            key_items.append(None if val is None else t)
        else:
            return jit_fn[grid](*args, **kwargs)

    key_items.extend((type(kwargs[ok]), kwargs[ok]) for ok in option_kws)
    cache_key: Any = tuple(key_items)
    device, fn_id = _GET_DEVICE(), id(jit_fn)
    dc = jit_fn.device_caches
    dev_entry = dc[device] if device in dc else None
    bucket = entries[device] if device in entries else None
    cache_ok = (
        dev_entry is not None
        and bool(dev_entry[0])
        and bucket is not None
        and bucket[0] is dev_entry[0]
    )
    if not cache_ok and bucket is not None:
        entries.pop(device, None)
        _FAST_FN_BY_ID.pop(fn_id, None)
    try:
        entry_box = (
            bucket[1][cache_key] if (cache_ok and cache_key in bucket[1]) else None
        )
    except TypeError:
        return jit_fn[grid](*args, **kwargs)
    if entry_box is None:
        try:
            hash(cache_key)
        except TypeError:
            cache_key = None
        return _fallback_record(jit_fn, grid, args, kwargs, device, cache_key, entries)

    rec = entry_box[0]
    entry_box[1] += 1
    shape_key = (n_pos, kw_names)
    mru_fn = entry_box[2][shape_key] if shape_key in entry_box[2] else None
    if mru_fn is None and entry_box[1] >= 2:
        mru_fn = _compile_mru_fast_closure(
            jit_fn, plan, device, dev_entry, dev_entry[0], rec, cache_key
        )
        if mru_fn is not None:
            entry_box[2][shape_key] = mru_fn
    if mru_fn is not None:
        _FAST_FN_BY_ID[fn_id] = mru_fn

    gt = type(grid)
    g = (
        grid
        if (gt is tuple or gt is list)
        else (grid({s[0]: v for s, v in zip(specs, vals)}) if callable(grid) else None)
    )
    if g is None or not 1 <= len(g) <= 3:
        return jit_fn[grid](*args, **kwargs)
    g0, g1, g2 = g[0], (g[1] if len(g) > 1 else 1), (g[2] if len(g) > 2 else 1)
    if g0 <= 0 or g1 <= 0 or g2 <= 0:
        return (
            rec[7]
            if (g0 >= 0 and g1 >= 0 and g2 >= 0)
            else jit_fn[grid](*args, **kwargs)
        )

    is_shared, fn_h, coop, pdl, pmeta, ann, sig, ck, c_launch = rec
    stream = _GET_STREAM(device)
    if is_shared:
        c_launch(
            g0,
            g1,
            g2,
            stream,
            fn_h,
            coop,
            pdl,
            pmeta,
            None,
            None,
            None,
            None,
            None,
            ann,
            sig,
            tuple(kernel_args),
        )
    else:
        c_launch(
            g0,
            g1,
            g2,
            stream,
            fn_h,
            coop,
            pdl,
            None,
            None,
            pmeta,
            None,
            None,
            None,
            *kernel_args,
        )
    return ck


def _fast_launch_slow(
    jit_fn: Any, grid: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Any:
    if (
        (not _RUNTIME_INITIALIZED and not _init_runtime())
        or type(jit_fn) is not _JIT_FUNCTION_CLS
        or is_cuda_stream_capturing()
        or _has_hooks_or_debug(jit_fn)
    ):
        return jit_fn[grid](*args, **kwargs)

    fn_id = id(jit_fn)
    fl = _FAST_STATE_BY_ID[fn_id] if fn_id in _FAST_STATE_BY_ID else None
    if fl is None:
        fl = [{}, {}]  # [plans, entries]
        _FAST_STATE_BY_ID[fn_id] = fl
        _FINALIZERS_BY_ID[fn_id] = weakref.finalize(jit_fn, _evict_fn_id, fn_id)
    plans, entries = fl
    kw_names = tuple(kwargs)
    shape_key = (len(args), kw_names)
    if shape_key in plans:
        plan = plans[shape_key]
        if plan is None:
            return jit_fn[grid](*args, **kwargs)
    else:
        plan = _build_call_plan(jit_fn, shape_key[0], kw_names)
        plans[shape_key] = plan
        if plan is None:
            return jit_fn[grid](*args, **kwargs)
    return _dispatch_bound_slow(jit_fn, grid, args, kwargs, plan, entries)


def fast_launch(jit_fn: Any, grid: Any, *args: Any, **kwargs: Any) -> Any:
    """Drop-in fast replacement for ``jit_fn[grid](*args, **kwargs)``."""
    k = id(jit_fn)
    if k in _FAST_FN_BY_ID:
        return _FAST_FN_BY_ID[k](jit_fn, grid, args, kwargs)
    return _fast_launch_slow(jit_fn, grid, args, kwargs)
