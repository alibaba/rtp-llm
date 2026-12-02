# SPDX-License-Identifier: Apache-2.0
"""Unified FP8 codecs, precision config, weight/KV quantization, and matmul dispatch."""

from __future__ import annotations

import functools
import importlib
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, NamedTuple, Optional, Tuple

__all__ = [
    "CFG_FP8",
    "CFG_FP8_KV_DTYPE",
    "CFG_FP8_KV_SCALE",
    "CFG_FP8_W8A16_MAX_ROWS",
    "CFG_FP8_WEIGHT_BLOCK",
    "CFG_FP8_WEIGHT_SCHEME",
    "E4M3_MAX",
    "E5M2_MAX",
    "FP8_DTYPES",
    "FP8_E4M3_MAX",
    "FP8_MODE_TOKENS",
    "KV_DTYPES",
    "WEIGHT_DTYPE",
    "WEIGHT_SCHEMES",
    "Fp8Config",
    "KvQuantizeSpec",
    "decode_e4m3",
    "decode_fp8",
    "dequant_blockwise_fp8",
    "dequantize_one_host",
    "e4m3_decode",
    "e4m3_decode_table",
    "encode_e4m3",
    "encode_fp8",
    "fp8_max_min",
    "kv_scale_nbytes",
    "kv_scale_shape",
    "parse_fp8_config",
    "quantize_blockwise_fp8",
    "quantize_kv_host",
    "quantize_kv_jax",
    "quantize_one_host",
    "quantized_matmul_jax",
    "w8a16_route",
]

E4M3_MAX = FP8_E4M3_MAX = 448.0
E5M2_MAX = 57344.0
FP8_DTYPES: Dict[str, Tuple[float, int, int]] = {
    "float8_e4m3fn": (E4M3_MAX, 7, 3),
    "float8_e5m2": (E5M2_MAX, 15, 2),
}
_MAX_BIASED_EXP: Dict[str, int] = {"float8_e4m3fn": 15, "float8_e5m2": 30}
_REF_DTYPE_NAMES: Dict[str, str] = {"fp8_e4m3": "float8_e4m3fn", "fp8_e5m2": "float8_e5m2"}
FP8_MODE_TOKENS = frozenset(("kv", "weights"))
WEIGHT_SCHEMES = frozenset(("per_channel", "per_tensor", "per_block"))
WEIGHT_DTYPE = "float8_e4m3fn"
KV_DTYPES: Dict[str, Tuple[int, int]] = {
    "fp8": (8, 1),
    "fp8_e4m3": (8, 1),
    "fp8_e5m2": (8, 1),
    "bfloat16": (16, 2),
}
_SCALE_ITEMSIZE: Dict[str, int] = {
    "float32": 4,
    "f32": 4,
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "f16": 2,
    "uint8": 1,
    "u8": 1,
    "fp8": 1,
    "fp8_e4m3": 1,
    "float8_e8m0fnu": 1,
}
CFG_FP8 = "fp8"
CFG_FP8_WEIGHT_SCHEME = "fp8_weight_scheme"
CFG_FP8_WEIGHT_BLOCK = "fp8_weight_block"
CFG_FP8_KV_DTYPE = "fp8_kv_dtype"
CFG_FP8_KV_SCALE = "fp8_kv_scale"
CFG_FP8_W8A16_MAX_ROWS = "fp8_w8a16_max_rows"
_DEFAULT_WEIGHT_BLOCK = (128, 128)
_VENDORED_UTIL_KEY = "_rtp_fp8_quantized_matmul_util"


def _np() -> Any:
    import numpy as np

    return np


def _jnp(caller: str = "jax path") -> Any:
    try:
        import jax.numpy as jnp  # type: ignore

        return jnp
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"{caller} requires jax (worker py3.12 plane)") from exc


def _fp8_spec(dtype: str) -> Tuple[float, int, int]:
    if dtype not in FP8_DTYPES:
        raise ValueError(f"unsupported fp8 dtype {dtype!r}; supported: {sorted(FP8_DTYPES)}")
    return FP8_DTYPES[dtype]


def fp8_max_min(dtype: str) -> Tuple[float, float]:
    m = _fp8_spec(dtype)[0]
    return m, -m


def _check_scheme(scheme: str) -> None:
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(f"weight scheme {scheme!r} invalid: expected one of {sorted(WEIGHT_SCHEMES)}")


def _normalize_kv_dtype(kv_dtype: str) -> str:
    raw = str(kv_dtype).lower().strip()
    key = "fp8_e4m3" if raw == "fp8" else raw
    if key not in _REF_DTYPE_NAMES:
        raise ValueError(f"kv_dtype {kv_dtype!r} invalid: expected one of {sorted(_REF_DTYPE_NAMES)}")
    return key


def _check_scale(name: str, value: Any, env_key: str) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}={value!r} invalid: expected positive finite float ({env_key})") from exc
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{name}={value!r} invalid: scale must be positive finite float ({env_key})")
    return scale


def encode_fp8(x: Any, dtype: str) -> Any:
    np = _np()
    max_v, bias, mbits = _fp8_spec(dtype)
    arr = np.asarray(x, dtype=np.float64)
    sign = np.signbit(arr)
    a = np.abs(arr)
    out = np.zeros(arr.shape, dtype=np.uint8)
    max_bits, nan_bits = (0x7E, 0x7F) if dtype == "float8_e4m3fn" else (0x7B, 0x7E)
    nan = np.isnan(a)
    sat = (a >= max_v) & ~nan
    out[nan] = np.uint8(nan_bits)
    out[sat] = np.uint8(max_bits)
    step = 2.0 ** (1 - bias - mbits)
    band = 2.0 ** (2 - bias)
    sub = (a > 0) & (a < band)
    if np.any(sub):
        e, m = np.divmod(
            np.clip(np.rint(a[sub] / step).astype(np.int64), 0, 1 << (mbits + 1)),
            1 << mbits,
        )
        out[sub] = (e.astype(np.uint8) << mbits) | m.astype(np.uint8)
    norm = (a > 0) & (a < max_v) & ~sub & ~sat & ~nan
    if np.any(norm):
        e = np.maximum(np.floor(np.log2(a[norm])).astype(np.int64), 2 - bias)
        mant = np.rint(a[norm] / (2.0 ** (e - mbits))) - (1 << mbits)
        carry = mant >= (1 << mbits)
        e = e + carry.astype(np.int64)
        mant = mant - carry * (1 << mbits)
        out[norm] = (np.minimum(e + bias, _MAX_BIASED_EXP[dtype]).astype(np.uint8) << mbits) | mant.astype(np.uint8)
    return np.where(sign, out | 0x80, out).astype(np.uint8)


def decode_fp8(bits: Any, dtype: str) -> Any:
    np = _np()
    _, bias, mbits = _fp8_spec(dtype)
    b = np.asarray(bits, dtype=np.uint8)
    sign = np.where(b & 0x80, -1.0, 1.0)
    body = (b & 0x7F).astype(np.int64)
    e = body >> mbits
    m = body & ((1 << mbits) - 1)
    val = sign * np.where(
        e == 0,
        m.astype(np.float64) * 2.0 ** (1 - bias - mbits),
        (1.0 + m.astype(np.float64) / (1 << mbits)) * 2.0 ** (e - bias),
    )
    if dtype == "float8_e4m3fn":
        return np.where(body == 0x7F, np.nan, val).astype(np.float32)
    return np.where(
        (e == 2 * bias + 1) & (m != 0),
        np.nan,
        np.where((e == 2 * bias + 1) & (m == 0), sign * np.inf, val),
    ).astype(np.float32)


@functools.lru_cache(maxsize=1)
def e4m3_decode_table() -> Any:
    np = _np()
    return decode_fp8(np.arange(256, dtype=np.uint8), "float8_e4m3fn")


@functools.lru_cache(maxsize=1)
def _e4m3_encode_lut() -> Any:
    np = _np()
    table = e4m3_decode_table()
    cands = np.where(np.isfinite(table))[0]
    keys = np.arange(1 << 15, dtype=np.uint32)
    rep = (((keys >> np.uint32(1)) << np.uint32(18)) | (keys & np.uint32(1))).view(np.float32)
    lut = np.full(1 << 15, 0x7F, dtype=np.uint8)
    fin = np.isfinite(rep)
    lut[fin] = cands[np.argmin(np.abs(rep[fin][:, None] - table[cands][None, :]), axis=1)].astype(np.uint8)
    return lut


def decode_e4m3(b: Any) -> Any:
    np = _np()
    return e4m3_decode_table()[np.asarray(b, dtype=np.uint8)]


e4m3_decode = decode_e4m3


def encode_e4m3(x: Any) -> Any:
    np = _np()
    xf = np.ascontiguousarray(x, dtype=np.float32)
    u = xf.reshape(-1).view(np.uint32)
    idx = ((u >> np.uint32(18)) << np.uint32(1)) | ((u & np.uint32(0x3FFFF)) != 0).astype(np.uint32)
    return _e4m3_encode_lut()[idx].reshape(xf.shape)


def dequant_blockwise_fp8(w_fp8: Any, scale_inv: Any, block: Any = 128) -> Any:
    np = _np()
    w = np.asarray(w_fp8)
    rows, cols = w.shape[-2], w.shape[-1]
    bh, bw = (int(block), int(block)) if type(block) is int else (int(block[0]), int(block[1]))
    br = -(-rows // bh)
    bc = -(-cols // bw)
    sc = np.asarray(scale_inv, dtype=np.float32)
    if sc.shape[-2:] != (br, bc):
        raise ValueError(f"scale_inv {sc.shape} != expected ({br}, {bc}) for block={block}")
    return (decode_e4m3(w) * sc[..., (np.arange(rows) // bh)[:, None], (np.arange(cols) // bw)[None, :]]).astype(
        np.float32
    )


def quantize_blockwise_fp8(w: Any, block: int = 128) -> Tuple[Any, Any]:
    np = _np()
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape[-2], wf.shape[-1]
    br = -(-rows // block)
    bc = -(-cols // block)
    padded = np.zeros((br * block, bc * block), dtype=np.float32)
    padded[:rows, :cols] = wf
    blocks = padded.reshape(br, block, bc, block).transpose(0, 2, 1, 3)
    scale_inv = (np.maximum(np.abs(blocks).max(axis=(2, 3)), 1e-12) / E4M3_MAX).astype(np.float32)
    q = encode_e4m3(blocks / scale_inv[..., None, None]).transpose(0, 2, 1, 3).reshape(br * block, bc * block)
    return q[:rows, :cols], scale_inv


def kv_scale_shape(
    num_pages: int, page_size: int, num_kv_heads: int, *, num_kv_tensors: int = 2
) -> Tuple[int, int, int]:
    for name, val in (
        ("num_pages", num_pages),
        ("page_size", page_size),
        ("num_kv_heads", num_kv_heads),
        ("num_kv_tensors", num_kv_tensors),
    ):
        if type(val) is not int or val < 1:
            raise ValueError(f"{name} must be a positive int, got {val!r}")
    return (num_pages, page_size, num_kv_heads * num_kv_tensors)


def kv_scale_nbytes(shape: Tuple[int, ...], scale_dtype: str = "float32", *, per_block: bool = False) -> int:
    key = str(scale_dtype).lower().strip()
    if key not in _SCALE_ITEMSIZE:
        raise ValueError(f"unsupported scale_dtype {scale_dtype!r}; supported: {sorted(_SCALE_ITEMSIZE)}")
    return math.prod(int(d) for d in (shape[1:] if per_block else shape)) * _SCALE_ITEMSIZE[key]


@dataclass(frozen=True)
class Fp8Config:
    kv: bool = False
    weights: bool = False
    weight_scheme: str = "per_channel"
    weight_block: Tuple[int, int] = _DEFAULT_WEIGHT_BLOCK
    kv_dtype: str = "fp8_e4m3"
    kv_scale: float = 1.0
    w8a16_max_rows: int = 0
    source: dict = field(default_factory=dict)

    def enabled(self) -> bool:
        return self.kv or self.weights

    def describe(self) -> str:
        modes = [m for m, on in (("kv", self.kv), ("weights", self.weights)) if on] or ["off"]
        return (
            f"fp8 modes={modes} weight_scheme={self.weight_scheme} weight_block={self.weight_block} "
            f"kv_dtype={self.kv_dtype} kv_scale={self.kv_scale} w8a16_max_rows={self.w8a16_max_rows}"
        )


def parse_fp8_config(source: Any = None) -> Fp8Config:
    e = source or {}
    keys = (
        CFG_FP8,
        CFG_FP8_WEIGHT_SCHEME,
        CFG_FP8_WEIGHT_BLOCK,
        CFG_FP8_KV_DTYPE,
        CFG_FP8_KV_SCALE,
        CFG_FP8_W8A16_MAX_ROWS,
    )
    norm = {k: ("" if e.get(k, "") is None else str(e.get(k, ""))) for k in keys}
    raw_mode = norm[CFG_FP8].strip().lower()
    kv_on = False
    weights_on = False
    if raw_mode and raw_mode != "off":
        tokens = [t.strip() for t in raw_mode.split(",")]
        bad = [t for t in tokens if t and t not in FP8_MODE_TOKENS]
        if bad:
            raise ValueError(f"{CFG_FP8}={norm[CFG_FP8]!r} invalid tokens {bad}")
        kv_on = "kv" in tokens
        weights_on = "weights" in tokens
    scheme = norm[CFG_FP8_WEIGHT_SCHEME].strip().lower() or "per_channel"
    _check_scheme(scheme)
    block = _DEFAULT_WEIGHT_BLOCK
    block_raw = norm[CFG_FP8_WEIGHT_BLOCK].strip()
    if block_raw:
        parts = [p for p in block_raw.replace(",", " ").split() if p]
        if len(parts) not in (1, 2):
            raise ValueError(f"{CFG_FP8_WEIGHT_BLOCK}={block_raw!r} invalid: expected int or 'h,w'")
        block = (int(parts[0]), int(parts[-1]))
        if block[0] <= 0 or block[1] <= 0 or scheme != "per_block":
            raise ValueError(f"{CFG_FP8_WEIGHT_BLOCK}={block_raw!r} invalid for scheme={scheme!r}")
    raw_kv = norm[CFG_FP8_KV_DTYPE].strip().lower() or "fp8_e4m3"
    kv_dtype = "fp8_e4m3" if raw_kv == "fp8" else raw_kv
    if kv_dtype not in KV_DTYPES:
        raise ValueError(f"{CFG_FP8_KV_DTYPE}={kv_dtype!r} invalid: expected one of {sorted(set(KV_DTYPES))}")
    kv_scale_raw = norm[CFG_FP8_KV_SCALE].strip().lower()
    if kv_scale_raw == "auto":
        raise ValueError(f"{CFG_FP8_KV_SCALE}=auto is not implemented: static scale requires calibration")
    kv_scale = _check_scale(CFG_FP8_KV_SCALE, kv_scale_raw, CFG_FP8_KV_SCALE) if kv_scale_raw else 1.0
    w_s = norm[CFG_FP8_W8A16_MAX_ROWS].strip()
    w8a16 = int(w_s) if w_s else 0
    if w8a16 < 0:
        raise ValueError(f"{CFG_FP8_W8A16_MAX_ROWS}={w8a16} must be >= 0")
    return Fp8Config(
        kv=kv_on,
        weights=weights_on,
        weight_scheme=scheme,
        weight_block=block,
        kv_dtype=kv_dtype,
        kv_scale=kv_scale,
        w8a16_max_rows=w8a16,
        source=norm,
    )


def _vendored_util() -> Any:
    cached = sys.modules.get(_VENDORED_UTIL_KEY)
    if cached is not None:
        return cached
    try:
        mod = importlib.import_module("rtp_llm.tpu.worker.kernels.fp8.quantized_matmul")
        _ = mod.quantize_tensor
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("quantized_matmul_jax requires jax and quantized_matmul wheel") from exc
    sys.modules[_VENDORED_UTIL_KEY] = mod
    return mod


def w8a16_route(rows: int, w8a16_max_rows: int) -> str:
    return "w8a16" if 0 < rows <= w8a16_max_rows else "w8a8"


def quantized_matmul_jax(x: Any, w_q: Any, w_scale: Any, w8a16_max_rows: int = 0) -> Any:
    jnp = _jnp("quantized_matmul_jax")
    quant_act = w8a16_route(int(x.shape[0]), int(w8a16_max_rows)) != "w8a16"
    return _vendored_util().xla_quantized_matmul(x, jnp.transpose(w_q), w_scale, quantize_activation=quant_act)


class _KvQuantizeSpecFields(NamedTuple):
    kv_dtype: str = "fp8_e4m3"
    k_scale: float = 1.0
    v_scale: float = 1.0


class KvQuantizeSpec(_KvQuantizeSpecFields):
    """Immutable validated FP8 KV quantization spec."""

    def __new__(
        cls,
        kv_dtype: str = "fp8_e4m3",
        k_scale: float = 1.0,
        v_scale: Optional[float] = None,
    ) -> "KvQuantizeSpec":
        norm_dt = _normalize_kv_dtype(kv_dtype)
        ks = _check_scale("k_scale", k_scale, "kv_scale")
        vs = _check_scale("v_scale", ks if v_scale is None else v_scale, "kv_scale")
        return super().__new__(cls, norm_dt, ks, vs)

    @classmethod
    def from_fp8_config(cls, cfg: Any) -> "KvQuantizeSpec":
        return cls(kv_dtype=cfg.kv_dtype, k_scale=cfg.kv_scale, v_scale=cfg.kv_scale)

    def describe(self) -> str:
        return f"kv_dtype={self.kv_dtype} k_scale={self.k_scale} v_scale={self.v_scale}"

    def kernel_scale_args(self) -> Dict[str, Any]:
        return {"q_scale": None, "k_scale": self.k_scale, "v_scale": self.v_scale}


def _kv_ref_name(scale: float, kv_dtype: str) -> str:
    if float(scale) == 0.0:
        raise ValueError("Quantization scale must be non-zero.")
    return _REF_DTYPE_NAMES[_normalize_kv_dtype(kv_dtype)]


def quantize_one_host(x: Any, scale: float, kv_dtype: str = "fp8_e4m3") -> Any:
    np = _np()
    name = _kv_ref_name(scale, kv_dtype)
    dmax, dmin = fp8_max_min(name)
    return encode_fp8(np.clip(np.asarray(x, dtype=np.float32) / np.float32(scale), dmin, dmax), name)


def dequantize_one_host(bits: Any, scale: float, kv_dtype: str = "fp8_e4m3") -> Any:
    np = _np()
    return (decode_fp8(np.asarray(bits, dtype=np.uint8), _kv_ref_name(scale, kv_dtype)) * np.float32(scale)).astype(
        np.float32
    )


def quantize_kv_host(key: Any, value: Optional[Any], spec: KvQuantizeSpec) -> Tuple[Any, Optional[Any]]:
    k_q = quantize_one_host(key, spec.k_scale, spec.kv_dtype)
    v_q = None if value is None else quantize_one_host(value, spec.v_scale, spec.kv_dtype)
    return k_q, v_q


def quantize_kv_jax(key: Any, value: Any, spec: KvQuantizeSpec) -> Tuple[Any, Any]:
    jnp = _jnp("quantize_kv_jax")
    dmax, dmin = fp8_max_min(_REF_DTYPE_NAMES[_normalize_kv_dtype(spec.kv_dtype)])
    dtype = jnp.float8_e4m3fn if spec.kv_dtype == "fp8_e4m3" else jnp.float8_e5m2

    def _q(x: Any, s: float) -> Any:
        return jnp.clip(jnp.asarray(x).astype(jnp.float32) / s, dmin, dmax).astype(dtype)

    return _q(key, spec.k_scale), (None if value is None else _q(value, spec.v_scale))
