# -*- coding: utf-8 -*-
"""Declarative weight inventory, pattern matching, YaRN/Hadamard tables, and lazy-JAX DevicePutFace."""

from __future__ import annotations

import contextlib
import math
import re
import types
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

from rtp_llm.tpu.worker.weights import safetensors_io as stio

__all__ = [
    "VERIFY_SAMPLE_ELEMS",
    "TensorSpec",
    "WeightPattern",
    "WeightMatch",
    "WeightInventory",
    "DevicePutFace",
    "read_safetensors_header",
    "load_shard_refs",
    "load_inventory",
    "classify_weight_name",
    "map_weight_name",
    "yarn_freqs_cis",
    "walsh_hadamard_matrix",
    "require_worker_jax",
    "arr_single_device",
    "put_dev",
    "place_for_stream",
    "block_ready_tree",
    "sample_indices",
    "bf16_u16_to_jax",
    "fp8_e4m3_to_jax_and_scale",
    "blockwise_dequant_fp8_to_bf16_jax",
    "verify_expert_rows",
    "verify_leaf_bits",
    "verify_expert_stack",
]

VERIFY_SAMPLE_ELEMS = 1 << 20
_BIT_TOKEN = {"bf16": "u16", "u16": "u16", "e4m3": "u8", "u8": "u8"}


def _np() -> Any:
    import numpy as np

    return np


@dataclass(frozen=True)
class TensorSpec:
    shape: Tuple[int, ...]
    dtype: str

    def numel(self) -> int:
        return math.prod(int(d) for d in self.shape) if self.shape else 1


@dataclass(frozen=True)
class WeightPattern:
    regex: str
    family: str
    key_format: str
    layers: str = "all"
    dtype: Union[str, Tuple[str, ...]] = "BF16"
    shape: Optional[Callable[[Any], Optional[Tuple[int, ...]]]] = None
    per_expert: bool = False


@dataclass(frozen=True)
class WeightMatch:
    checkpoint_name: str
    pattern: WeightPattern
    layer: Optional[int] = None
    expert: Optional[int] = None

    @property
    def family(self) -> str:
        return self.pattern.family

    @property
    def runner_key(self) -> str:
        ex = self.expert if self.expert is not None else ""
        return self.pattern.key_format.format(
            L=self.layer if self.layer is not None else "", E=ex, S=ex
        )

    def expected_shape(self, cfg: Any) -> Optional[Tuple[int, ...]]:
        return None if self.pattern.shape is None else self.pattern.shape(cfg)

    @property
    def expected_dtype(self) -> Tuple[str, ...]:
        dt = self.pattern.dtype
        return (dt,) if type(dt) is str else tuple(dt)


@dataclass(frozen=True)
class WeightInventory:
    tensors: Dict[str, TensorSpec]
    shards: Tuple[str, ...]
    header_bytes: int = 0
    file_bytes: int = 0


def read_safetensors_header(
    path: str, spec_cls: Type[TensorSpec] = TensorSpec
) -> Dict[str, TensorSpec]:
    return stio.read_safetensors_header(path, spec_cls=spec_cls)


def _scan_auto(
    model_dir: str,
    *,
    indexed: Optional[bool],
    pattern: str,
    error: stio.ErrorFactory,
) -> stio.ShardScan:
    return stio.scan_checkpoint(
        model_dir, indexed=indexed, pattern=pattern, error=error
    )


def load_shard_refs(
    model_dir: str,
    *,
    indexed: Optional[bool] = None,
    pattern: str = stio.SHARD_PATTERN,
    error: stio.ErrorFactory = stio.CheckpointError,
) -> Dict[str, stio.TensorRef]:
    return _scan_auto(model_dir, indexed=indexed, pattern=pattern, error=error).refs


def load_inventory(
    model_dir: str,
    *,
    indexed: Optional[bool] = None,
    pattern: str = stio.SHARD_PATTERN,
    spec_cls: Type[TensorSpec] = TensorSpec,
    error: stio.ErrorFactory = stio.CheckpointError,
) -> WeightInventory:
    sc = _scan_auto(model_dir, indexed=indexed, pattern=pattern, error=error)
    return WeightInventory(
        {n: spec_cls(r.shape, r.dtype) for n, r in sc.refs.items()},
        sc.shards,
        sc.header_bytes,
        sc.file_bytes,
    )


def classify_weight_name(
    name: str, patterns: Sequence[WeightPattern]
) -> Tuple[WeightMatch, ...]:
    out: List[WeightMatch] = []
    for pat in patterns:
        m = re.fullmatch(pat.regex, name)
        if m is None:
            continue
        g = m.groupdict()
        sh = g["S"] if "S" in g else None
        layer = int(g["L"]) if ("L" in g and g["L"] is not None) else None
        expert = (
            int(sh)
            if sh is not None
            else (int(g["E"]) if ("E" in g and g["E"] is not None) else None)
        )
        out.append(WeightMatch(name, pat, layer, expert))
    return tuple(out)


def map_weight_name(
    name: str,
    patterns: Sequence[WeightPattern],
    match_ok: Optional[Callable[[WeightMatch], bool]] = None,
    *,
    error: stio.ErrorFactory = ValueError,
) -> WeightMatch:
    cands = classify_weight_name(name, patterns)
    if not cands:
        raise error(f"unknown checkpoint weight name {name!r}")
    valid = [c for c in cands if (True if match_ok is None else match_ok(c))]
    if len(valid) != 1:
        raise error(
            f"ambiguous/invalid weight mapping for {name!r}: {len(cands)} candidates, {len(valid)} valid"
        )
    return valid[0]


def yarn_freqs_cis(
    head_dim: int,
    seq_len: int,
    *,
    theta: float,
    factor: float,
    original_seq_len: int,
    beta_fast: int,
    beta_slow: int,
    positions: Optional[Any] = None,
) -> Any:
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    np = _np()
    if float(factor) > 1.0:
        from rtp_llm.tpu.worker.modules.base.rope import yarn_inv_freq_np

        freqs = yarn_inv_freq_np(head_dim, theta, factor, original_seq_len, beta_fast, beta_slow)
    else:
        freqs = 1.0 / np.power(
            np.float32(theta), np.arange(0, head_dim, 2, dtype=np.float32) / head_dim
        )
    t = np.arange(seq_len, dtype=np.int64) if positions is None else np.asarray(positions)
    return np.exp(1j * np.outer(t, freqs).astype(np.float32)).astype(np.complex64)


def walsh_hadamard_matrix(dim: int) -> Any:
    if dim < 1 or dim & (dim - 1):
        raise ValueError(f"dim must be a power of two, got {dim}")
    np = _np()
    mat = np.ones((1, 1), dtype=np.float32)
    while mat.shape[0] < dim:
        mat = np.block([[mat, mat], [mat, -mat]]).astype(np.float32)
    return mat * np.float32(dim**-0.5)


def require_worker_jax() -> Tuple[Any, Any, Any]:
    try:
        import jax
        import jax.lax as lax
        import jax.numpy as jnp
    except ImportError as exc:
        raise RuntimeError(f"TPU worker execution requires jax/jaxlib: {exc}") from exc
    return jax, lax, jnp


def _is_jax_array(arr: Any) -> bool:
    return arr is not None and type(arr).__module__.startswith(("jax", "jaxlib"))


def _is_real_jax(jax_mod: Any, devices: Sequence[Any]) -> bool:
    return (
        type(jax_mod) is types.ModuleType
        and jax_mod.__name__ == "jax"
        and bool(devices)
        and type(devices[0]).__module__.startswith(("jaxlib", "jax"))
    )


def arr_single_device(arr: Any) -> Any:
    if _is_jax_array(arr):
        devs = arr.devices()
        return next(iter(devs)) if len(devs) == 1 else None
    if arr is not None and type(arr).__name__ == "FakeQ38Array":
        return arr.device
    return None


def put_dev(x: Any, dev: Any) -> Any:
    if x is None or dev is None or arr_single_device(x) == dev:
        return x
    jax_mod = require_worker_jax()[0]
    from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

    return _spmd.put_to_target(jax_mod, x, dev)


def block_ready_tree(items: Sequence[Any]) -> None:
    for item in items:
        if _is_jax_array(item):
            item.block_until_ready()


def sample_indices(numel: int, limit: int = VERIFY_SAMPLE_ELEMS) -> Any:
    np = _np()
    if numel <= limit:
        return np.arange(numel, dtype=np.int64)
    return np.unique(np.linspace(0, numel - 1, limit).astype(np.int64))


def _native_ml_dtypes(jax_mod: Any, devices: Sequence[Any]) -> Tuple[Any, Any]:
    if not _is_real_jax(jax_mod, devices):
        return None, None
    try:
        import ml_dtypes  # noqa: PLC0415

        return ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn
    except ImportError:
        return None, None


def _local_devices_for(jax_mod: Any, devices: Tuple[Any, ...]) -> Tuple[Any, ...]:
    if not devices:
        return ()
    if type(jax_mod) is types.ModuleType and not _is_real_jax(jax_mod, devices):
        return devices
    local = list(jax_mod.local_devices())
    if not local:
        return devices
    from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

    local_ids = set(_spmd.device_ids(local))
    matched = [d for i, d in enumerate(devices) if _spmd.device_id(d, i) in local_ids]
    return tuple(matched) if matched else tuple(local)


class DevicePutFace:
    """Thin H2D placement/bitcast seam supporting real JAX, multi-host local wrapping, and test doubles."""

    def __init__(self, jax: Any, lax: Any, jnp: Any, devices: Sequence[Any]) -> None:
        self.jax = jax
        self.lax = lax
        self.jnp = jnp
        self.devices = tuple(devices)
        self.is_real_jax = _is_real_jax(jax, self.devices)
        self.local_devices = _local_devices_for(jax, self.devices)
        self.put_calls: List[Tuple[Tuple[int, ...], str, int]] = []
        self._bf16_dtype, self._f8_dtype = _native_ml_dtypes(jax, self.devices)

    def target_device(self, device_idx: int) -> Any:
        pool = self.local_devices or self.devices
        return pool[int(device_idx) % len(pool)]

    def put_dev(self, host: Any, device_idx: int) -> Any:
        return self.jax.device_put(host, self.target_device(device_idx))

    def put_bf16(self, host_f32: Any, device_idx: int) -> Any:
        from rtp_llm.tpu.worker.runtime import bf16_wire

        return self._put_u16(bf16_wire.f32_to_bf16_u16(host_f32), device_idx)

    def put_bf16_bits(self, u16_stack: Any, device_idx: int) -> Any:
        return self._put_u16(u16_stack, device_idx)

    def _put_bits(
        self, raw: Any, tag: str, native_dt: Any, jax_dt: Any, device_idx: int
    ) -> Any:
        arr = _np().ascontiguousarray(raw)
        self.put_calls.append((tuple(arr.shape), tag, device_idx))
        target = self.target_device(device_idx)
        if native_dt is not None:
            return self.jax.device_put(arr.view(native_dt), target)
        return self.lax.bitcast_convert_type(self.jax.device_put(arr, target), jax_dt)

    def put_e4m3(self, u8_stack: Any, device_idx: int) -> Any:
        return self._put_bits(
            u8_stack, "e4m3", self._f8_dtype, self.jnp.float8_e4m3fn, device_idx
        )

    def put_u8(self, u8_stack: Any, device_idx: int) -> Any:
        np = _np()
        arr = np.ascontiguousarray(u8_stack, dtype=np.uint8)
        self.put_calls.append((tuple(arr.shape), "u8", device_idx))
        return self.jax.device_put(arr, self.target_device(device_idx))

    def _put_u16(self, u16: Any, device_idx: int) -> Any:
        return self._put_bits(
            u16, "bf16", self._bf16_dtype, self.jnp.bfloat16, device_idx
        )

    def put_f32(self, host: Any, device_idx: int) -> Any:
        np = _np()
        arr = np.asarray(host, np.float32)
        self.put_calls.append((tuple(arr.shape), "fp32", device_idx))
        return self.jax.device_put(arr, self.target_device(device_idx))

    def _bits(self, leaf: Any, token: str) -> Any:
        bit = _BIT_TOKEN[token] if token in _BIT_TOKEN else None
        if bit == "u16":
            return self.lax.bitcast_convert_type(leaf, self.jnp.uint16)
        if bit == "u8":
            return self.lax.bitcast_convert_type(leaf, self.jnp.uint8)
        return leaf

    def sample_bits(self, leaf: Any, token: str, indices: Any) -> Any:
        np = _np()
        ia = np.asarray(indices)
        dev = arr_single_device(leaf)
        if dev is not None:
            from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

            dev = _spmd.ensure_local_device(self.jax, dev)
        idx_dev = self.jax.device_put(ia, dev) if dev is not None else self.jnp.asarray(ia)
        return np.asarray(self._bits(leaf, token).reshape(-1)[idx_dev])

    def read_row_bits(self, leaf: Any, token: str, row: int) -> Any:
        return _np().asarray(self._bits(leaf, token)[row])


def _place_for_stream(jax_mod: Any, arr: Any, device: Any) -> Any:
    if device is None:
        import jax.numpy as jnp_mod

        return jnp_mod.asarray(arr)
    from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

    return _spmd.put_to_target(jax_mod, arr, device)


place_for_stream = _place_for_stream


def _stream_dev_ctx(jax_mod: Any, device: Any) -> Any:
    if device is None or "Sharding" in {c.__name__ for c in type(device).__mro__}:
        return contextlib.nullcontext()
    from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

    return jax_mod.default_device(_spmd.ensure_local_device(jax_mod, device))


def bf16_u16_to_jax(u16_arr: Any, device: Any = None) -> Any:
    np = _np()
    jax, lax, jnp = require_worker_jax()
    placed = _place_for_stream(jax, np.asarray(u16_arr, dtype=np.uint16), device)
    return lax.bitcast_convert_type(placed, jnp.bfloat16)


def fp8_e4m3_to_jax_and_scale(
    u8_arr: Any, scale_arr: Any, device: Any = None, *, transpose_last2: bool = False
) -> Tuple[Any, Any]:
    np = _np()
    jax, lax, jnp = require_worker_jax()
    w_u8 = _place_for_stream(jax, np.asarray(u8_arr, dtype=np.uint8), device)
    s_np = np.asarray(scale_arr)
    if s_np.dtype == np.uint16:
        s_dev = bf16_u16_to_jax(s_np.astype(np.uint16), device).astype(jnp.float32)
    else:
        s_dev = _place_for_stream(jax, s_np.astype(np.float32), device)
    if transpose_last2:
        with _stream_dev_ctx(jax, device):
            w_u8 = jnp.swapaxes(w_u8, -2, -1) if w_u8.ndim >= 2 else w_u8
            s_dev = jnp.swapaxes(s_dev, -2, -1) if s_dev.ndim >= 2 else s_dev
    return lax.bitcast_convert_type(w_u8, jnp.float8_e4m3fn), s_dev


def blockwise_dequant_fp8_to_bf16_jax(
    w_arr: Any,
    scale_arr: Any,
    block_size: Tuple[int, int] = (128, 128),
    device: Any = None,
    out_dtype: str = "bfloat16",
) -> Any:
    np = _np()
    jax, _, jnp = require_worker_jax()
    br, bc = int(block_size[0]), int(block_size[1])
    is_jax = type(w_arr).__module__.startswith(("jax", "jaxlib"))
    if not is_jax and np.asarray(w_arr).dtype == np.uint8:
        w_fp8, s_f32 = fp8_e4m3_to_jax_and_scale(
            np.asarray(w_arr, np.uint8), scale_arr, device
        )
    else:
        w_fp8 = _place_for_stream(jax, w_arr, device)
        s_f32 = _place_for_stream(jax, scale_arr, device).astype(jnp.float32)
    rows, cols = w_fp8.shape[-2], w_fp8.shape[-1]
    sr = (rows + br - 1) // br
    sc = (cols + bc - 1) // bc
    pr = sr * br - rows
    pc = sc * bc - cols
    with _stream_dev_ctx(jax, device):
        wf = w_fp8.astype(jnp.float32)
        if pr or pc:
            wf = jnp.pad(wf, (*[(0, 0)] * (wf.ndim - 2), (0, pr), (0, pc)))
        lead = wf.shape[:-2]
        out = (
            wf.reshape(*lead, sr, br, sc, bc) * s_f32.reshape(*lead, sr, 1, sc, 1)
        ).reshape(*lead, sr * br, sc * bc)[..., :rows, :cols]
        return out.astype(jnp.bfloat16 if out_dtype == "bfloat16" else jnp.float32)


def verify_expert_rows(num_experts: int) -> Tuple[int, ...]:
    e = int(num_experts)
    return () if e < 1 else tuple(dict.fromkeys((0, e // 3, e // 2, e - 1)))


def verify_leaf_bits(
    put: DevicePutFace,
    leaf: Any,
    host_bits: Any,
    what: str,
    *,
    error: stio.ErrorFactory = ValueError,
) -> None:
    np = _np()
    fh = np.ascontiguousarray(host_bits).reshape(-1)
    idx = sample_indices(fh.size)
    if not np.array_equal(np.asarray(put.sample_bits(leaf, "u16", idx)).reshape(-1), fh[idx]):
        raise error(f"{what} device readback mismatch ({idx.size}/{fh.size})")


def verify_expert_stack(
    put: DevicePutFace,
    leaf: Any,
    host_stack: Any,
    token: str,
    rows: Sequence[int],
    what: str,
    *,
    error: stio.ErrorFactory = ValueError,
) -> None:
    np = _np()
    for row in rows:
        if not np.array_equal(
            put.read_row_bits(leaf, token, int(row)),
            np.ascontiguousarray(host_stack[int(row)]),
        ):
            raise error(f"{what} row {row} readback mismatch")
