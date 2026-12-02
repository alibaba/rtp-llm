# SPDX-License-Identifier: Apache-2.0
"""FP8 KV cache pool layout, geometry helpers, and RPA v3 packed adapter (zero top-level JAX/NumPy)."""

from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from .fp8 import CFG_FP8_KV_DTYPE, KV_DTYPES, _REF_DTYPE_NAMES, _jnp, kv_scale_nbytes, kv_scale_shape

__all__ = [
    "KV_DTYPES",
    "Fp8KvCache",
    "Fp8KvPoolSpec",
    "dtype_bits",
    "dtype_itemsize",
    "dtype_packing",
    "fp8_kv_cache_shape",
    "kv_block_nbytes",
    "kv_scale_nbytes",
    "kv_scale_shape",
    "pd_view_dtype",
    "resolve_jax_kv_dtype",
]

_JAX_KV_DTYPE_NAMES: Dict[str, str] = {**_REF_DTYPE_NAMES, "bfloat16": "bfloat16"}


def _align_to(x: int, a: int) -> int:
    if a <= 0:
        raise ValueError(f"align_to step must be positive, got {a}")
    return (x + a - 1) // a * a


def _norm_kv(kv_dtype: str) -> str:
    raw = str(kv_dtype).lower().strip()
    key = "fp8_e4m3" if raw == "fp8" else raw
    if key not in _JAX_KV_DTYPE_NAMES:
        raise ValueError(f"{CFG_FP8_KV_DTYPE}={kv_dtype!r} invalid: expected one of {sorted(_JAX_KV_DTYPE_NAMES)}")
    return key


def dtype_bits(kv_dtype: str) -> int:
    return KV_DTYPES[_norm_kv(kv_dtype)][0]


def dtype_itemsize(kv_dtype: str) -> int:
    return KV_DTYPES[_norm_kv(kv_dtype)][1]


def dtype_packing(kv_dtype: str) -> int:
    return 32 // dtype_bits(kv_dtype)


def pd_view_dtype(kv_dtype: str) -> str:
    return "uint16" if dtype_itemsize(kv_dtype) == 2 else "uint8"


def kv_block_nbytes(shape: Tuple[int, ...], kv_dtype: str) -> int:
    return math.prod(int(d) for d in shape[1:]) * dtype_itemsize(kv_dtype)


def fp8_kv_cache_shape(
    total_num_pages: int,
    page_size: int,
    actual_num_kv_heads: int,
    actual_head_dim: int,
    kv_dtype: str,
) -> Tuple[int, int, int, int, int]:
    p = dtype_packing(kv_dtype)
    return (
        int(total_num_pages),
        int(page_size),
        _align_to(actual_num_kv_heads * 2, p) // p,
        p,
        _align_to(actual_head_dim, 128),
    )


def _require_jax(caller: str) -> Tuple[Any, Any]:
    jnp = _jnp(caller)
    import jax  # type: ignore

    return jax, jnp


def resolve_jax_kv_dtype(kv_dtype: str) -> Any:
    _, jnp = _require_jax("resolve_jax_kv_dtype")
    name = _JAX_KV_DTYPE_NAMES[_norm_kv(kv_dtype)]
    dtype_map = {
        "float8_e4m3fn": jnp.float8_e4m3fn,
        "float8_e5m2": jnp.float8_e5m2,
        "bfloat16": jnp.bfloat16,
    }
    return jnp.dtype(dtype_map[name])


def _validate_unique_ints(items: Any, limit: int, plural: str, singular: str) -> List[int]:
    if type(items) not in (list, tuple) or not items:
        raise ValueError(f"{plural} must be a non-empty list[int], got {items!r}")
    out: List[int] = []
    seen = set()
    for v in items:
        if type(v) is not int or not 0 <= v < limit or v in seen:
            raise ValueError(f"invalid or duplicate {singular} {v!r} for [0, {limit})")
        seen.add(v)
        out.append(int(v))
    return out


class _Fp8KvPoolSpecFields(NamedTuple):
    num_layers: int
    num_pages: int
    page_size: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: str = "fp8_e4m3"


class Fp8KvPoolSpec(_Fp8KvPoolSpecFields):
    """Immutable validated FP8 KV cache pool specification."""

    def __new__(
        cls,
        num_layers: int,
        num_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: str = "fp8_e4m3",
    ) -> "Fp8KvPoolSpec":
        for name, val in (
            ("num_layers", num_layers),
            ("num_pages", num_pages),
            ("page_size", page_size),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
        ):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        norm_dt = _norm_kv(kv_dtype)
        if head_dim <= 64:
            raise ValueError(f"head_dim {head_dim} <= 64 belongs to the hd64 kernel variant")
        return super().__new__(cls, num_layers, num_pages, page_size, num_kv_heads, head_dim, norm_dt)

    @property
    def kv_packing(self) -> int:
        return dtype_packing(self.kv_dtype)

    @property
    def kv_bits(self) -> int:
        return dtype_bits(self.kv_dtype)

    @property
    def itemsize(self) -> int:
        return dtype_itemsize(self.kv_dtype)

    @property
    def shape(self) -> Tuple[int, int, int, int, int]:
        return fp8_kv_cache_shape(
            self.num_pages, self.page_size, self.num_kv_heads, self.head_dim, self.kv_dtype
        )

    @property
    def block_shape(self) -> Tuple[int, ...]:
        return self.shape[1:]

    @property
    def block_nbytes(self) -> int:
        return kv_block_nbytes(self.shape, self.kv_dtype)

    @property
    def flat_shape(self) -> Tuple[int, int, int]:
        return (self.num_pages * self.page_size, self.shape[2] * self.shape[3], self.shape[4])

    @property
    def pd_view_dtype(self) -> str:
        return pd_view_dtype(self.kv_dtype)

    @property
    def scale_shape(self) -> Tuple[int, int, int]:
        return kv_scale_shape(self.num_pages, self.page_size, self.num_kv_heads)

    @property
    def scale_block_nbytes(self) -> int:
        return kv_scale_nbytes(self.scale_shape, per_block=True)

    def describe(self) -> str:
        return (
            f"kv_dtype={self.kv_dtype} shape={list(self.shape)} "
            f"block_nbytes={self.block_nbytes} packing={self.kv_packing}"
        )


class Fp8KvCache:
    """FP8 KV cache pool with RPA v3 packed 5-D layout and PD block byte I/O."""

    pool_layout = "rpa_v3_packed"

    def __init__(
        self,
        num_layers: int,
        num_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: str = "fp8_e4m3",
        device: Optional[Any] = None,
    ) -> None:
        self.spec = Fp8KvPoolSpec(num_layers, num_pages, page_size, num_kv_heads, head_dim, kv_dtype)
        self.num_layers = self.spec.num_layers
        self.num_pages = self.spec.num_pages
        self.page_size = self.spec.page_size
        self.num_kv_heads = self.spec.num_kv_heads
        self.head_dim = self.spec.head_dim
        self.shape = self.spec.shape
        _, jnp = _require_jax("Fp8KvCache")
        self._kv_dtype_obj = resolve_jax_kv_dtype(self.spec.kv_dtype)
        self._check_kernel_shape_parity()
        self.layers: List[Any] = [
            jnp.zeros(self.shape, dtype=self._kv_dtype_obj, device=device) for _ in range(num_layers)
        ]

    def _check_kernel_shape_parity(self) -> None:
        from rtp_llm.tpu.worker.kernels._whl_loader import get_dtype_packing

        kp = get_dtype_packing(self._kv_dtype_obj)
        if kp != self.spec.kv_packing:
            raise RuntimeError(f"kv_packing mismatch: spec {self.spec.kv_packing} vs {kp}")
        try:
            from rtp_llm.tpu.worker.kernels.rpa_v3 import get_kv_cache_shape
        except SyntaxError:
            if sys.version_info >= (3, 11):
                raise
            return
        ks = tuple(
            int(s)
            for s in get_kv_cache_shape(
                self.num_pages, self.page_size, self.num_kv_heads, self.head_dim, self._kv_dtype_obj
            )
        )
        if ks != self.shape:
            raise RuntimeError(f"fp8_kv_cache_shape mirror drift: spec {self.shape} vs kernel {ks}")

    @property
    def kv_bits(self) -> int:
        return self.spec.kv_bits

    def flat_view(self, layer: int) -> Any:
        return self.layers[layer].reshape(
            self.num_pages * self.page_size, self.shape[2] * self.shape[3], self.shape[4]
        )

    def replace_layer(self, layer: int, updated: Any) -> None:
        self.layers[layer] = updated

    def block_shape(self) -> Tuple[int, ...]:
        return self.shape[1:]

    def block_nbytes(self) -> int:
        return self.spec.block_nbytes

    def _validate_block_layer_spec(self, blocks: Any, layers: Any) -> Tuple[List[int], List[int]]:
        nb = _validate_unique_ints(blocks, self.num_pages, "blocks", "block id")
        nl = (
            list(range(self.num_layers))
            if layers is None
            else _validate_unique_ints(layers, self.num_layers, "layers", "layer")
        )
        return nb, nl

    def read_blocks(self, blocks: List[int], layers: Optional[List[int]] = None) -> bytes:
        import numpy as np

        nb, nl = self._validate_block_layer_spec(blocks, layers)
        jax, jnp = _require_jax("Fp8KvCache.read_blocks")
        index = jnp.asarray(nb, dtype=jnp.int32)
        vdt = np.dtype(self.spec.pd_view_dtype)
        return b"".join(
            np.ascontiguousarray(jax.device_get(self.layers[l][index])).view(vdt).tobytes() for l in nl
        )

    def write_blocks(
        self,
        blocks: List[int],
        layers: Optional[List[int]],
        payload: bytes,
        *,
        expected_scale: Optional[Tuple[float, float]] = None,
        received_scale: Optional[Tuple[float, float]] = None,
    ) -> int:
        if (expected_scale is not None or received_scale is not None) and (
            expected_scale is None
            or received_scale is None
            or (float(expected_scale[0]), float(expected_scale[1]))
            != (float(received_scale[0]), float(received_scale[1]))
        ):
            raise ValueError(f"FP8 KV scale mismatch: expected {expected_scale}, received {received_scale}")
        nb, nl = self._validate_block_layer_spec(blocks, layers)
        if type(payload) not in (bytes, bytearray, memoryview):
            raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
        per_layer_bytes = len(nb) * self.block_nbytes()
        expected = per_layer_bytes * len(nl)
        if len(payload) != expected:
            raise ValueError(
                f"payload size mismatch: got {len(payload)} bytes, expected {expected} (kv_dtype={self.spec.kv_dtype})"
            )
        import numpy as np

        jax, jnp = _require_jax("Fp8KvCache.write_blocks")
        host = np.frombuffer(payload, dtype=self.spec.pd_view_dtype)
        elems = per_layer_bytes // self.spec.itemsize
        shape = (len(nb),) + self.block_shape()
        index = jnp.asarray(nb, dtype=jnp.int32)
        for i, layer in enumerate(nl):
            chunk = jnp.asarray(host[i * elems : (i + 1) * elems]).reshape(shape).view(self._kv_dtype_obj)
            self.layers[layer] = self.layers[layer].at[index].set(
                jax.device_put(chunk, self.layers[layer].device)
            )
        return expected
