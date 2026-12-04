# -*- coding: utf-8 -*-
"""Deterministic PJRT serialized executable disk cache (L3 runtime, lazy JAX)."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import inspect
import json
import os
import pickle
import shutil
import threading
import types
from typing import Any, Mapping, Optional, Sequence, Tuple

from . import compile_cache

__all__ = [
    "EXEC_DISK_CACHE_ENV", "EXEC_DISK_MAX_BYTES_ENV", "EXEC_DISK_MIN_FREE_BYTES_ENV",
    "EXEC_DISK_SUBDIR", "ExecDiskCache", "ExecDiskCacheStats", "build_exec_cache_key",
    "exec_disk_cache_enabled", "get_default_cache", "reset_default_cache",
]

EXEC_DISK_CACHE_ENV = "RTP_TPU_EXEC_DISK_CACHE"
EXEC_DISK_MAX_BYTES_ENV = "RTP_TPU_EXEC_DISK_CACHE_MAX_BYTES"
EXEC_DISK_MIN_FREE_BYTES_ENV = "RTP_TPU_EXEC_DISK_CACHE_MIN_FREE_BYTES"
EXEC_DISK_SUBDIR = "rtp_exec_v1"
_DEFAULT_MAX_BYTES = 16 * (1 << 30)
_DEFAULT_MIN_FREE_BYTES = 512 * (1 << 20)
_FORMAT_VERSION = 1
_MAGIC = b"RTPEXEC1\n"
_FALSE_TOKENS = frozenset(("0", "false", "no", "off"))
_TRUE_TOKENS = frozenset(("1", "true", "yes", "on"))


@dataclass(frozen=True)
class ExecDiskCacheStats:
    enabled: bool
    scope_dir: str
    scope_key: str
    hits: int
    misses: int
    saves: int
    fallbacks: int
    errors: int


@dataclass
class _MutableStats:
    hits: int = 0
    misses: int = 0
    saves: int = 0
    fallbacks: int = 0
    errors: int = 0


def _resolve_platform(*, platform: Optional[str] = None, jax_mod: Any = None, devices: Optional[Sequence[Any]] = None) -> str:
    if platform is not None:
        return str(platform).strip().lower()
    if devices and devices[0] is not None and "platform" in dir(devices[0]) and devices[0].platform is not None:
        return str(devices[0].platform).strip().lower()
    try:
        jm = jax_mod if jax_mod is not None else _import_jax()
    except Exception:  # noqa: BLE001
        return ""
    try:
        if "devices" in dir(jm) and (devs := jm.devices()) and "platform" in dir(devs[0]) and devs[0].platform is not None:
            return str(devs[0].platform).strip().lower()
    except Exception:  # noqa: BLE001
        pass
    try:
        if "default_backend" in dir(jm):
            return str(jm.default_backend() or "").strip().lower()
    except Exception:  # noqa: BLE001
        pass
    return ""


def exec_disk_cache_enabled(
    explicit: Optional[bool] = None, *, platform: Optional[str] = None, jax_mod: Any = None, devices: Optional[Sequence[Any]] = None,
) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(EXEC_DISK_CACHE_ENV, "").strip().lower()
    if raw in _FALSE_TOKENS:
        return False
    return True if raw in _TRUE_TOKENS else _resolve_platform(platform=platform, jax_mod=jax_mod, devices=devices) == "tpu"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _import_jax() -> Any:
    import jax

    return jax


def _jaxlib_version() -> str:
    try:
        import jaxlib

        return str(jaxlib.__version__)
    except Exception:  # noqa: BLE001
        return "unknown"


def _is_partition_spec(tobj: type) -> bool:
    return tobj.__name__ in ("PartitionSpec", "P") and (tobj.__module__ == "jax" or tobj.__module__.startswith("jax."))


def _pspec_sig(obj: Any, depth: int = 0) -> list[Any]:
    d_spec = dir(obj)
    parts = obj.partitions if "partitions" in d_spec else obj
    sig: list[Any] = ["PartitionSpec", [_canon_sig(x, depth + 1) for x in parts]]
    if "unreduced" in d_spec and obj.unreduced:
        uk = str(obj.unreduced_kind) if ("unreduced_kind" in d_spec and obj.unreduced_kind is not None) else ""
        sig.append(["unreduced", sorted(str(a) for a in obj.unreduced), uk])
    if "reduced" in d_spec and obj.reduced:
        sig.append(["reduced", sorted(str(a) for a in obj.reduced)])
    return sig


def _sharding_sig(sh: Any) -> Any:
    if sh is None:
        return "none"
    dset = dir(sh)
    if "mesh" in dset and "spec" in dset:
        mesh = sh.mesh
        m_dir = dir(mesh)
        m_devs = tuple(int(d.id) for d in mesh.devices.flat) if "devices" in m_dir else ()
        m_axes = tuple(str(a) for a in mesh.axis_names) if "axis_names" in m_dir else ()
        m_shp = (
            tuple(int(x) for x in mesh.devices.shape)
            if "devices" in m_dir
            else (tuple(int(x) for x in mesh.shape_tuple) if "shape_tuple" in m_dir else ())
        )
        m_at = tuple(str(t) for t in mesh.axis_types) if "axis_types" in m_dir else ()
        spec_sig = _pspec_sig(sh.spec) if _is_partition_spec(type(sh.spec)) else repr(sh.spec)
        return ("named", spec_sig, m_axes, m_shp, m_devs, m_at, str(sh.memory_kind) if "memory_kind" in dset else "")
    if "device_set" in dset:
        return ("devset", tuple(sorted(int(d.id) for d in sh.device_set)), str(sh.memory_kind) if "memory_kind" in dset else "")
    if _is_partition_spec(type(sh)):
        return _pspec_sig(sh)
    return repr(sh)


def _canon_obj(obj: Any) -> Any:
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if type(obj) is bytes:
        return ("bytes", obj.hex())
    if _is_partition_spec(type(obj)):
        return _pspec_sig(obj)
    if type(obj) in (tuple, list):
        return [type(obj).__name__, [_canon_obj(x) for x in obj]]
    if type(obj) in (set, frozenset):
        return [type(obj).__name__, sorted(repr(x) for x in obj)]
    if type(obj) is dict:
        return [[_canon_obj(k), _canon_obj(v)] for k, v in sorted(obj.items(), key=lambda kv: repr(kv[0]))]
    if "_asdict" in dir(obj):
        return [type(obj).__name__, _canon_obj(obj._asdict())]
    return repr(obj)


def _canon_sig(obj: Any, depth: int = 0) -> Any:
    if depth > 12:
        return ("depth_cap", type(obj).__qualname__)
    tobj = type(obj)
    if obj is None or tobj in (bool, int, str):
        return obj
    if tobj is float:
        return repr(obj) if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if tobj is bytes:
        return ("bytes", obj.hex())
    if tobj is complex:
        return ("complex", repr(obj.real), repr(obj.imag))
    if tobj is slice:
        return ("slice", _canon_sig(obj.start, depth + 1), _canon_sig(obj.stop, depth + 1), _canon_sig(obj.step, depth + 1))
    if tobj is range:
        return ("range", obj.start, obj.stop, obj.step)
    if tobj is type:
        return ("type", obj.__module__, obj.__qualname__)
    if tobj is types.ModuleType:
        return ("module", obj.__name__)
    if _is_partition_spec(tobj):
        return _pspec_sig(obj, depth)
    if tobj in (tuple, list):
        return [tobj.__name__, [_canon_sig(x, depth + 1) for x in obj]]
    if tobj in (set, frozenset):
        return [tobj.__name__, sorted(json.dumps(_canon_sig(x, depth + 1), sort_keys=True) for x in obj)]
    if tobj is dict:
        return [
            [_canon_sig(k, depth + 1), _canon_sig(v, depth + 1)]
            for k, v in sorted(obj.items(), key=lambda kv: json.dumps(_canon_sig(kv[0], depth + 1), sort_keys=True))
        ]
    if "_asdict" in dir(tobj) and "_fields" in dir(tobj):
        return [tobj.__qualname__, _canon_sig(obj._asdict(), depth + 1)]
    if "__dataclass_params__" in dir(tobj) and "__dataclass_fields__" in dir(tobj) and tobj.__dataclass_params__.frozen:
        return [tobj.__qualname__, [[f, _canon_sig(tobj.__getattribute__(obj, f), depth + 1)] for f in tobj.__dataclass_fields__]]
    if "_value_" in dir(obj) and "_name_" in dir(obj) and "__members__" in dir(tobj):
        return [tobj.__qualname__, obj._name_, _canon_sig(obj._value_, depth + 1)]
    if "shape" in dir(obj) and "dtype" in dir(obj):
        return ("arr_shape", tuple(int(d) for d in obj.shape), str(obj.dtype))
    if tobj.__name__.endswith("Sharding") and (tobj.__module__ == "jax" or tobj.__module__.startswith("jax.")):
        return _sharding_sig(obj)
    return ("obj", tobj.__module__, tobj.__qualname__)


def _code_sig(code: types.CodeType, seen_codes: set[int]) -> Any:
    cid = id(code)
    if cid in seen_codes:
        return ("code_ref", code.co_name)
    seen_codes.add(cid)
    consts = [_code_sig(c, seen_codes) if type(c) is types.CodeType else _canon_sig(c) for c in code.co_consts]
    return [
        code.co_name, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
        code.co_flags, code.co_code.hex(), list(code.co_names), list(code.co_freevars), consts,
    ]


def _is_fn_like(obj: Any) -> bool:
    d = dir(obj)
    return "__code__" in d or "_fun" in d or type(obj) is functools.partial or ("__func__" in d and "__self__" in d)


_IMMUTABLE_CONST_TYPES = (bool, int, float, str, bytes, tuple, frozenset)


def _collect_co_names(code: types.CodeType, out: set[str], seen: set[int]) -> None:
    cid = id(code)
    if cid in seen:
        return
    seen.add(cid)
    out.update(code.co_names)
    for c in code.co_consts:
        if type(c) is types.CodeType:
            _collect_co_names(c, out, seen)


def _mod_attr_sigs(
    mod: types.ModuleType, names_set: set[str], depth: int, seen: set[int], seen_codes: set[int],
) -> Optional[list[Any]]:
    mname = str(mod.__name__) if "__name__" in dir(mod) else ""
    if not mname.startswith("rtp_llm."):
        return None
    m_dir = set(dir(mod))
    out: list[Any] = []
    for attr_nm in sorted(names_set):
        if attr_nm.startswith("__") or attr_nm not in m_dir:
            continue
        try:
            av = object.__getattribute__(mod, attr_nm)
        except Exception:  # noqa: BLE001
            continue
        if _is_fn_like(av):
            out.append([attr_nm, _fn_code_sig(av, depth + 1, seen, seen_codes)])
        elif type(av) in _IMMUTABLE_CONST_TYPES:
            out.append([attr_nm, _canon_sig(av)])
    return out


def _fn_code_sig(fn: Any, depth: int = 0, seen: Optional[set[int]] = None, seen_codes: Optional[set[int]] = None) -> Any:
    if fn is None:
        return "none"
    seen = set() if seen is None else seen
    seen_codes = set() if seen_codes is None else seen_codes
    if depth > 8:
        return ("depth_cap", type(fn).__qualname__)
    fid = id(fn)
    if fid in seen:
        return ("fn_ref", type(fn).__qualname__)
    seen.add(fid)
    d = dir(fn)
    if "_fun" in d and fn._fun is not fn:
        ji = fn._jit_info if "_jit_info" in d else None
        sa = tuple(int(i) for i in ji.static_argnums) if (ji is not None and "static_argnums" in dir(ji) and ji.static_argnums) else ()
        sn = tuple(str(k) for k in ji.static_argnames) if (ji is not None and "static_argnames" in dir(ji) and ji.static_argnames) else ()
        return ["jit", sa, sn, _fn_code_sig(fn._fun, depth + 1, seen, seen_codes)]
    if type(fn) is functools.partial:
        return ["partial", _fn_code_sig(fn.func, depth + 1, seen, seen_codes), _canon_sig(fn.args), _canon_sig(fn.keywords)]
    if "__func__" in d and "__self__" in d:
        return ["bound", _canon_sig(fn.__self__), _fn_code_sig(fn.__func__, depth + 1, seen, seen_codes)]
    if "__code__" in d:
        code = fn.__code__
        names_set: set[str] = set()
        _collect_co_names(code, names_set, set())
        cls_items = []
        if "__closure__" in d and fn.__closure__:
            for nm, cell in zip(code.co_freevars, fn.__closure__):
                try:
                    val = cell.cell_contents
                except ValueError:
                    cls_items.append([nm, "empty_cell"])
                    continue
                vd = dir(val)
                if nm == "axis_names" and "in_specs" in code.co_freevars and "out_specs" in code.co_freevars:
                    continue
                elif _is_fn_like(val):
                    cls_items.append([nm, _fn_code_sig(val, depth + 1, seen, seen_codes)])
                elif type(val) is types.ModuleType and (msigs := _mod_attr_sigs(val, names_set, depth, seen, seen_codes)) is not None:
                    cls_items.append([nm, ("module_refs", val.__name__, msigs)])
                elif nm in ("in_specs", "out_specs", "check_vma", "check_rep"):
                    cls_items.append([nm, _canon_sig(val)])
                elif nm == "mesh" and "devices" in vd and "axis_names" in vd:
                    m_at = tuple(str(t) for t in val.axis_types) if "axis_types" in vd else ()
                    cls_items.append([nm, tuple(str(a) for a in val.axis_names), tuple(int(x) for x in val.devices.shape), tuple(int(x.id) for x in val.devices.flat), m_at])
                elif type(val) in (list, dict, set):
                    cls_items.append([nm, type(val).__name__])
                else:
                    cls_items.append([nm, _canon_sig(val)])
        glob_fns = []
        if "__globals__" in d and type(fn.__globals__) is dict:
            gl = fn.__globals__
            fn_mod = str(gl["__name__"]) if "__name__" in gl else ""
            for nm in sorted(names_set):
                if nm not in gl or nm.startswith("__"):
                    continue
                gv = gl[nm]
                if type(gv) is types.ModuleType:
                    if (msigs := _mod_attr_sigs(gv, names_set, depth, seen, seen_codes)):
                        for attr_nm, sig in msigs:
                            glob_fns.append([f"{nm}.{attr_nm}", sig])
                elif _is_fn_like(gv):
                    gmod = str(gv.__module__) if "__module__" in dir(gv) else ""
                    if gmod.startswith("rtp_llm.") or (fn_mod and gmod == fn_mod):
                        glob_fns.append([nm, _fn_code_sig(gv, depth + 1, seen, seen_codes)])
                elif fn_mod.startswith("rtp_llm.") and type(gv) in _IMMUTABLE_CONST_TYPES:
                    glob_fns.append([nm, _canon_sig(gv)])
        defs = _canon_sig(fn.__defaults__) if "__defaults__" in d else None
        kwdefs = _canon_sig(fn.__kwdefaults__) if "__kwdefaults__" in d else None
        return ["fn", _code_sig(code, seen_codes), defs, kwdefs, cls_items, glob_fns]
    if "__wrapped__" in d and fn.__wrapped__ is not fn:
        return ["wrapped", _fn_code_sig(fn.__wrapped__, depth + 1, seen, seen_codes)]
    tf = type(fn)
    if "__call__" in dir(tf) and "__code__" in dir(tf.__call__):
        return ["callable_cls", tf.__module__, tf.__qualname__, _fn_code_sig(tf.__call__, depth + 1, seen, seen_codes)]
    return ("callable", tf.__module__, tf.__qualname__)


def _extract_lowered_and_out_sig(
    jm: Any, fn: Any, lowered: Any, out_tree: Any, out_avals: Any,
) -> Tuple[str, Any, str]:
    eff_lo = lowered if lowered is not None else (fn if (fn is not None and "out_tree" in dir(fn) and "as_text" in dir(fn)) else None)
    if out_tree is not None:
        ot_sig = str(out_tree) if type(out_tree).__name__ == "PyTreeDef" else str(jm.tree_util.tree_structure(out_tree))
    elif eff_lo is not None and "out_tree" in dir(eff_lo) and eff_lo.out_tree is not None:
        ot_sig = str(eff_lo.out_tree)
    else:
        ot_sig = "unspecified"
    raw_avals = out_avals if out_avals is not None else (eff_lo.out_info if (eff_lo is not None and "out_info" in dir(eff_lo)) else None)
    if raw_avals is not None:
        av_leaves, av_tree = jm.tree_util.tree_flatten(raw_avals)
        oa_sig: Any = [str(av_tree), [_canon_obj(_arg_leaf_sig(leaf)) for leaf in av_leaves]]
    else:
        oa_sig = "unspecified"
    if eff_lo is not None and "as_text" in dir(eff_lo):
        hlo_sig = hashlib.sha256(str(eff_lo.as_text()).encode("utf-8")).hexdigest()
    else:
        hlo_sig = "none"
    return ot_sig, oa_sig, hlo_sig


def _arg_leaf_sig(leaf: Any) -> Any:
    dset = dir(leaf)
    if "shape" in dset and "dtype" in dset:
        sh = leaf.sharding if "sharding" in dset else None
        return ("arr", tuple(int(d) for d in leaf.shape), str(leaf.dtype), _sharding_sig(sh))
    return ("py", type(leaf).__name__, _canon_obj(leaf))


def _extract_jit_meta(
    fn: Any, out_shardings: Any, donate_argnums: Any, compiler_options: Optional[Mapping[str, Any]],
) -> Tuple[Any, Tuple[int, ...], Tuple[Tuple[str, str], ...]]:
    eff_out = out_shardings
    eff_donate: Tuple[int, ...] = (
        (int(donate_argnums),) if type(donate_argnums) is int else (tuple(int(i) for i in donate_argnums) if donate_argnums is not None else ())
    )
    eff_opts: Tuple[Tuple[str, str], ...] = (
        tuple(sorted((str(k), str(v)) for k, v in compiler_options.items())) if compiler_options is not None else ()
    )
    if fn is not None and "_jit_info" in dir(fn):
        ji = fn._jit_info
        if eff_out is None and "out_shardings_leaves" in dir(ji):
            eff_out = (
                repr(ji.out_shardings_treedef) if "out_shardings_treedef" in dir(ji) else "",
                tuple(_sharding_sig(s) for s in ji.out_shardings_leaves),
            )
        if donate_argnums is None and "donate_argnums" in dir(ji) and ji.donate_argnums:
            eff_donate = tuple(int(i) for i in ji.donate_argnums)
        if compiler_options is None and "compiler_options_kvs" in dir(ji) and ji.compiler_options_kvs:
            eff_opts = tuple(sorted((str(k), str(v)) for k, v in ji.compiler_options_kvs))
    return eff_out, eff_donate, eff_opts


def _devices_from_shardings(leaves: Sequence[Any]) -> Optional[Tuple[Any, ...]]:
    for item in leaves:
        sh = item.sharding if "sharding" in dir(item) else item
        if sh is not None and "mesh" in dir(sh) and "devices" in dir(sh.mesh):
            return tuple(sh.mesh.devices.flat)
    dev_ids_seen: list[Any] = []
    seen_set: set[int] = set()
    for item in leaves:
        sh = item.sharding if "sharding" in dir(item) else item
        if sh is None or "device_set" not in dir(sh):
            continue
        for dev in sorted(sh.device_set, key=lambda d: int(d.id)):
            if (did := int(dev.id)) not in seen_set:
                seen_set.add(did)
                dev_ids_seen.append(dev)
    return tuple(dev_ids_seen) if dev_ids_seen else None


def _resolve_devices(
    jm: Any, fn: Any, sample_args: Sequence[Any], out_shardings: Any, devices: Optional[Sequence[Any]]
) -> Tuple[Any, ...]:
    if devices is not None:
        return tuple(devices)
    arg_leaves, _ = jm.tree_util.tree_flatten(tuple(sample_args))
    if (from_args := _devices_from_shardings(arg_leaves)) is not None:
        return from_args
    if out_shardings is not None and (from_out := _devices_from_shardings(jm.tree_util.tree_flatten(out_shardings)[0])) is not None:
        return from_out
    if fn is not None and "_jit_info" in dir(fn):
        ji = fn._jit_info
        for vals in (ji.out_shardings_leaves if "out_shardings_leaves" in dir(ji) else (), ji.in_shardings_leaves if "in_shardings_leaves" in dir(ji) else ()):
            if vals and (found := _devices_from_shardings(vals)) is not None:
                return found
        if "device" in dir(ji) and ji.device is not None:
            return (ji.device,)
    return tuple(jm.devices())


def _device_topology_sig(devices: Sequence[Any]) -> Tuple[Tuple[int, int, Tuple[int, ...], str], ...]:
    return tuple(
        (int(d.id), int(d.process_index) if "process_index" in dir(d) else 0, tuple(int(c) for c in d.coords) if "coords" in dir(d) else (), str(d.device_kind) if "device_kind" in dir(d) else "")
        for d in devices
    )


def build_exec_cache_key(
    *, scope_key: str, logical_key: Any, fn: Any, sample_args: Sequence[Any], jax_mod: Any = None,
    platform: Optional[str] = None, devices: Optional[Sequence[Any]] = None, out_shardings: Any = None,
    donate_argnums: Any = None, compiler_options: Optional[Mapping[str, Any]] = None,
    lowered: Any = None, out_tree: Any = None, out_avals: Any = None,
) -> str:
    jm = jax_mod if jax_mod is not None else _import_jax()
    eff_devs = _resolve_devices(jm, fn, sample_args, out_shardings, devices)
    arg_leaves, in_tree = jm.tree_util.tree_flatten(tuple(sample_args))
    eff_out, eff_donate, eff_opts = _extract_jit_meta(fn, out_shardings, donate_argnums, compiler_options)
    out_sig = (
        eff_out if (type(eff_out) is tuple and len(eff_out) == 2 and type(eff_out[0]) is str)
        else (tuple(_sharding_sig(s) for s in jm.tree_util.tree_flatten(eff_out)[0]) if eff_out is not None else "unspecified")
    )
    ot_sig, oa_sig, hlo_sig = _extract_lowered_and_out_sig(jm, fn, lowered, out_tree, out_avals)
    fn_code_digest = hashlib.sha256(
        json.dumps(_fn_code_sig(fn), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {
        "fmt": EXEC_DISK_SUBDIR, "v": _FORMAT_VERSION, "scope_key": str(scope_key),
        "logical_key": _canon_obj(logical_key),
        "jax": str(jm.__version__) if "__version__" in dir(jm) else "unknown",
        "jaxlib": _jaxlib_version(),
        "platform": str(platform) if platform is not None else str(jm.default_backend()),
        "devices": _canon_obj(_device_topology_sig(eff_devs)),
        "in_tree": repr(in_tree),
        "in_avals": [_canon_obj(_arg_leaf_sig(leaf)) for leaf in arg_leaves],
        "out_sharding": _canon_obj(out_sig),
        "out_tree": ot_sig,
        "out_avals": oa_sig,
        "hlo": hlo_sig,
        "fn_code": fn_code_digest,
        "donate_argnums": list(eff_donate),
        "compiler_options": [[k, v] for k, v in eff_opts],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _has_disk_budget(cdir: str, needed_bytes: int, *, min_free_bytes: int, max_cache_bytes: int) -> bool:
    os.makedirs(cdir, exist_ok=True)
    if shutil.disk_usage(cdir).free - needed_bytes < min_free_bytes or max_cache_bytes <= 0:
        return False
    total = 0
    for fn in os.listdir(cdir):
        if fn.endswith(".pjrt"):
            try:
                total += os.path.getsize(os.path.join(cdir, fn))
            except OSError:
                continue
    return (total + needed_bytes) <= max_cache_bytes


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def _compiled_device_ids(compiled: Any, fallback_devices: Sequence[Any]) -> Tuple[int, ...]:
    if "_executable" in dir(compiled) and "_unloaded_executable" in dir(compiled._executable):
        unloaded = compiled._executable._unloaded_executable
        if "device_list" in dir(unloaded) and unloaded.device_list is not None:
            return tuple(int(d.id) for d in unloaded.device_list)
    return tuple(int(d.id) for d in fallback_devices)


class ExecDiskCache:
    """Thread-safe serialized PJRT executable disk cache under ``<scope_dir>/rtp_exec_v1``."""

    def __init__(
        self, *, scope_dir: Optional[str] = None, scope_key: Optional[str] = None,
        enabled: Optional[bool] = None, jax_mod: Any = None, platform: Optional[str] = None,
        min_free_bytes: Optional[int] = None, max_cache_bytes: Optional[int] = None,
    ) -> None:
        self._explicit_scope_dir, self._explicit_scope_key, self._explicit_enabled = scope_dir, scope_key, enabled
        self._jax_mod, self._platform = jax_mod, platform
        self._min_free_bytes = _env_int(EXEC_DISK_MIN_FREE_BYTES_ENV, _DEFAULT_MIN_FREE_BYTES) if min_free_bytes is None else max(0, int(min_free_bytes))
        self._max_cache_bytes = _env_int(EXEC_DISK_MAX_BYTES_ENV, _DEFAULT_MAX_BYTES) if max_cache_bytes is None else max(0, int(max_cache_bytes))
        self._lock, self._stats = threading.Lock(), _MutableStats()

    @property
    def enabled(self) -> bool:
        return bool(self.scope_dir()) and exec_disk_cache_enabled(self._explicit_enabled, platform=self._platform, jax_mod=self._jax_mod)

    def scope_dir(self) -> Optional[str]:
        return os.path.expanduser(self._explicit_scope_dir) if self._explicit_scope_dir else compile_cache.active_scope_dir()

    def scope_key(self) -> str:
        return str(self._explicit_scope_key) if self._explicit_scope_key else str(compile_cache.active_scope_key() or "")

    def cache_dir(self) -> Optional[str]:
        return os.path.join(sdir, EXEC_DISK_SUBDIR) if (sdir := self.scope_dir()) else None

    def artifact_path(self, digest: str) -> Optional[str]:
        return os.path.join(cdir, f"{digest}.pjrt") if (cdir := self.cache_dir()) else None

    def _compute_digest(
        self, logical_key: Any, fn: Any, sample_args: Sequence[Any], *, devices: Optional[Sequence[Any]] = None,
        out_shardings: Any = None, donate_argnums: Any = None, compiler_options: Optional[Mapping[str, Any]] = None,
        lowered: Any = None, out_tree: Any = None, out_avals: Any = None,
    ) -> Tuple[Any, Tuple[Any, ...], str]:
        jm = self._jax_mod if self._jax_mod is not None else _import_jax()
        eff_devs = _resolve_devices(jm, fn, sample_args, out_shardings, devices)
        digest = build_exec_cache_key(
            scope_key=self.scope_key(), logical_key=logical_key, fn=fn, sample_args=sample_args, jax_mod=jm,
            platform=self._platform, devices=eff_devs, out_shardings=out_shardings,
            donate_argnums=donate_argnums, compiler_options=compiler_options,
            lowered=lowered, out_tree=out_tree, out_avals=out_avals,
        )
        return jm, eff_devs, digest

    def load(
        self, logical_key: Any, fn: Any, sample_args: Sequence[Any], *, devices: Optional[Sequence[Any]] = None,
        out_shardings: Any = None, donate_argnums: Any = None, compiler_options: Optional[Mapping[str, Any]] = None,
        lowered: Any = None, out_tree: Any = None, out_avals: Any = None,
    ) -> Optional[Any]:
        if not self.enabled:
            return None
        art_path: Optional[str] = None
        try:
            jm, eff_devs, digest = self._compute_digest(
                logical_key, fn, sample_args, devices=devices, out_shardings=out_shardings,
                donate_argnums=donate_argnums, compiler_options=compiler_options,
                lowered=lowered, out_tree=out_tree, out_avals=out_avals,
            )
            if not exec_disk_cache_enabled(self._explicit_enabled, platform=self._platform, jax_mod=jm, devices=eff_devs):
                return None
            path = self.artifact_path(digest)
            if not path or not os.path.isfile(path):
                with self._lock:
                    self._stats.misses += 1
                return None
            art_path = path
            with open(path, "rb") as fh:
                blob = fh.read()
            if not blob.startswith(_MAGIC):
                raise ValueError("corrupt exec disk cache magic")
            fmt_ver, dev_ids, raw_exec, in_tree, loaded_out_tree = pickle.loads(blob[len(_MAGIC) :])
            if int(fmt_ver) != _FORMAT_VERSION:
                raise ValueError(f"exec cache format mismatch: {fmt_ver!r}")
            exp_ot, _, _ = _extract_lowered_and_out_sig(jm, fn, lowered, out_tree, out_avals)
            if exp_ot != "unspecified" and str(loaded_out_tree) != exp_ot:
                raise ValueError("exec cache out_tree mismatch")
            by_id = {int(d.id): d for d in jm.devices()}
            from jax.experimental import serialize_executable as _se

            if "execution_devices" in inspect.signature(_se.deserialize_and_load).parameters:
                compiled = _se.deserialize_and_load(
                    raw_exec, in_tree, loaded_out_tree, execution_devices=tuple(by_id[int(did)] for did in dev_ids)
                )
            else:
                compiled = _se.deserialize_and_load(raw_exec, in_tree, loaded_out_tree)
            with self._lock:
                self._stats.hits += 1
            return compiled
        except Exception:  # noqa: BLE001
            if art_path:
                try:
                    os.unlink(art_path)
                except OSError:
                    pass
            with self._lock:
                self._stats.errors += 1
                self._stats.fallbacks += 1
            return None

    def save(
        self, logical_key: Any, fn: Any, sample_args: Sequence[Any], compiled: Any, *,
        devices: Optional[Sequence[Any]] = None, out_shardings: Any = None, donate_argnums: Any = None,
        compiler_options: Optional[Mapping[str, Any]] = None,
        lowered: Any = None, out_tree: Any = None, out_avals: Any = None,
    ) -> bool:
        if not self.enabled or compiled is None:
            return False
        try:
            jm, eff_devs, digest = self._compute_digest(
                logical_key, fn, sample_args, devices=devices, out_shardings=out_shardings,
                donate_argnums=donate_argnums, compiler_options=compiler_options,
                lowered=lowered, out_tree=out_tree, out_avals=out_avals,
            )
            if not exec_disk_cache_enabled(self._explicit_enabled, platform=self._platform, jax_mod=jm, devices=eff_devs):
                return False
            path, cdir = self.artifact_path(digest), self.cache_dir()
            if not path or not cdir:
                return False
            from jax.experimental import serialize_executable as _se

            raw_exec, in_tree, out_tree = _se.serialize(compiled)
            dev_ids = _compiled_device_ids(compiled, eff_devs)
            payload = _MAGIC + pickle.dumps((_FORMAT_VERSION, dev_ids, raw_exec, in_tree, out_tree), protocol=pickle.HIGHEST_PROTOCOL)
            if not _has_disk_budget(cdir, len(payload), min_free_bytes=self._min_free_bytes, max_cache_bytes=self._max_cache_bytes):
                with self._lock:
                    self._stats.fallbacks += 1
                return False
            _atomic_write(path, payload)
            with self._lock:
                self._stats.saves += 1
            return True
        except Exception:  # noqa: BLE001
            with self._lock:
                self._stats.errors += 1
                self._stats.fallbacks += 1
            return False

    def stats(self) -> ExecDiskCacheStats:
        with self._lock:
            return ExecDiskCacheStats(
                enabled=self.enabled, scope_dir=str(self.scope_dir() or ""), scope_key=self.scope_key(),
                hits=self._stats.hits, misses=self._stats.misses, saves=self._stats.saves,
                fallbacks=self._stats.fallbacks, errors=self._stats.errors,
            )

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = _MutableStats()


@dataclass
class _CacheHolder:
    instance: Optional[ExecDiskCache] = None


_DEFAULT_CACHE = _CacheHolder()


def get_default_cache() -> ExecDiskCache:
    if _DEFAULT_CACHE.instance is None:
        _DEFAULT_CACHE.instance = ExecDiskCache()
    return _DEFAULT_CACHE.instance


def reset_default_cache() -> None:
    _DEFAULT_CACHE.instance = None
