# SPDX-License-Identifier: Apache-2.0
"""Unified OCP MXFP4/MXFP8/UE8M0 codecs and DSV4.1/GLM5.3/Kimi MoE W4A8 weight conversions."""

from __future__ import annotations

import importlib
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from rtp_llm.tpu.worker.kernels.mxfp_moe.quantize import (
    E8M0_BIAS,
    E8M0_MAX_CODE,
    FP4_E2M1_MAX,
    MXFP_GROUP_SIZE,
    _E2M1_LUT,
    codes_to_e2m1_values,
    dequant_mxfp4_g32 as dequant_mxfp4_g32_jax,
    dequant_mxfp8_g32,
    e8m0_to_fp32,
    encode_e8m0_from_absmax,
    full_e8m0_unit,
    has_native_e8m0,
    has_native_fp4,
    ingest_ocp_mxfp4_g32,
    pack_e2m1_nibbles_u8,
    quantize_mxfp8_g32,
    quantize_weight_mxfp4_g32,
    unpack_e2m1_nibbles_u8,
)

from .fp8 import FP8_E4M3_MAX, dequant_blockwise_fp8, e4m3_decode_table

__all__ = [
    "BF16",
    "DEFAULT_SILU_CLAMP_LIMIT",
    "DSV41_EXPERT_GEOMETRY",
    "E2M1_CODE_VALUES_F32",
    "E2M1_MAX",
    "E4M3FN_CODE_VALUES_F32",
    "E8M0_BIAS",
    "E8M0_DEVICE_DECODE_ENV",
    "E8M0_INF_F32_BITS",
    "E8M0_MAX_CODE",
    "E8M0_MAX_EXP",
    "E8M0_MIN_EXP",
    "E8M0_NAN_F32_BITS",
    "E8M0_SUBNORMAL_F32_BITS",
    "FF_POLICIES",
    "FP4_E2M1_MAX",
    "FP4_GROUP_SIZE",
    "FP4_PACK_PER_U32",
    "FP8_BLOCK_SHAPE",
    "FP8_E4M3_MAX",
    "GIB",
    "MXFP_GROUP_SIZE",
    "RAW_EXPERT_KEYS",
    "REQUANT_BLOCK_SIZE",
    "UE8M0_ENCODE_ENV",
    "UPSTREAM_CLAMP_ACT_NAME",
    "ConvertExpertLayerResult",
    "as_raw_u8_host",
    "bf16_u16_to_f32",
    "bind_expert_layer",
    "codes_to_e2m1_values",
    "convert_expert_layer",
    "convert_mxfp4",
    "decode_e8m0_u8",
    "dequant_fp8_blockwise",
    "dequant_mxfp4_g32",
    "dequant_mxfp4_g32_host",
    "dequant_mxfp4_g32_jax",
    "dequant_mxfp4_reference",
    "dequant_mxfp8_g32",
    "dtype_max_reciprocal_f32",
    "e8m0_device_decode_enabled",
    "e8m0_to_fp32",
    "e8m0_to_fp32_bits",
    "e8m0_to_fp32_host_bits",
    "encode_e8m0_from_absmax",
    "encode_ue8m0_scale_host",
    "f32_to_bf16_u16",
    "full_e8m0_unit",
    "fuse_act_for_swiglu_limit",
    "has_native_e8m0",
    "has_native_fp4",
    "ingest_ocp_mxfp4_g32",
    "load_quant_fn",
    "pack_e2m1_kmajor",
    "pack_e2m1_nibbles_u8",
    "pack_e2m1_pairs",
    "parse_clamp_limit",
    "quantize_block_scale_hygiene",
    "quantize_moe_blk_sharded",
    "quantize_moe_mxfp4_g32_chunked",
    "quantize_moe_w4a8_b256_chunked",
    "quantize_mxfp8_g32",
    "quantize_sharded_moe_leaf",
    "quantize_weight_mxfp4_g32",
    "reciprocal_scale",
    "requant_f32_to_block512",
    "requant_mxfp4_g32_to_block512",
    "round_to_e2m1_codes",
    "safe_inverse_scale",
    "ue8m0_encode_enabled",
    "unpack_e2m1_codes",
    "unpack_e2m1_nibbles_u8",
    "unpack_e2m1_pairs",
    "validate_fused_gate_up_geometry",
    "validate_quantization_config",
    "w4a8_moe_supported",
]

E8M0_DEVICE_DECODE_ENV = "TPU_E8M0_DEVICE_DECODE"
UE8M0_ENCODE_ENV = "TPU_UE8M0_ENCODE"
E8M0_MIN_EXP = -127
E8M0_MAX_EXP = 127
E8M0_SUBNORMAL_F32_BITS = 1 << 22
E8M0_INF_F32_BITS = 0xFF << 23
E8M0_NAN_F32_BITS = 0x7FC00000
FP4_GROUP_SIZE = MXFP_GROUP_SIZE
FP4_PACK_PER_U32 = 8
FP8_BLOCK_SHAPE = (128, 128)
REQUANT_BLOCK_SIZE = 512
FF_POLICIES = ("inf", "nan")
GIB = 1 << 30
BF16 = 2
E2M1_MAX = FP4_E2M1_MAX
E2M1_CODE_VALUES_F32 = np.array(_E2M1_LUT, dtype=np.float32)
E4M3FN_CODE_VALUES_F32 = e4m3_decode_table()
RAW_EXPERT_KEYS = ("w1", "w1_scale", "w2", "w2_scale", "w3", "w3_scale")
DSV41_EXPERT_GEOMETRY = {
    "n_layers": 40,
    "n_experts": 384,
    "inter": 2304,
    "hidden": 5120,
    "topk": 6,
    "n_shared": 1,
}
DEFAULT_SILU_CLAMP_LIMIT = 10.0
UPSTREAM_CLAMP_ACT_NAME = "silu_and_mul_with_clamp"
_SUPPORTED_QUANT_CONFIG = {
    "quant_method": frozenset({"fp8"}),
    "activation_scheme": frozenset({"dynamic"}),
    "scale_fmt": frozenset({"ue8m0"}),
    "expert_dtype": frozenset({"fp4"}),
}
_OFF_TOKENS = ("", "0", "false", "no", "off")
_ON_TOKENS = ("1", "true", "yes", "on")
_DEFAULT_BLOCK_SIZE = 256
_DEFAULT_EXPERT_CHUNK = 8
_LEAF_QUANT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _jax_mods() -> Tuple[Any, Any, Any]:
    import jax
    import jax.numpy as jnp
    from jax import lax

    return jax, jnp, lax


def _is_jax(x: Any) -> bool:
    mod = type(x).__module__
    return mod == "jax" or mod.startswith(("jax.", "jaxlib."))


def _bf16_wire() -> Any:
    return importlib.import_module("rtp_llm.tpu.worker.runtime.bf16_wire")


def _t_last2(a: Any) -> Any:
    return np.transpose(a, (0, 2, 1)) if a.ndim == 3 else a.T


def _parse_bool_env(var_name: str, env: Optional[Mapping[str, Any]] = None) -> bool:
    src = os.environ if env is None else env
    raw = src[var_name] if var_name in src else ""
    if raw is None or type(raw) is bool:
        return bool(raw)
    if type(raw) is not str:
        raise ValueError(f"{var_name} expects bool or string token, got {raw!r}")
    tok = raw.strip().lower()
    if tok in _OFF_TOKENS:
        return False
    if tok in _ON_TOKENS:
        return True
    raise ValueError(f"{var_name} invalid bool token {raw!r}")


def e8m0_device_decode_enabled(env: Optional[Mapping[str, Any]] = None) -> bool:
    return _parse_bool_env(E8M0_DEVICE_DECODE_ENV, env)


def ue8m0_encode_enabled(env: Optional[Mapping[str, Any]] = None) -> bool:
    return _parse_bool_env(UE8M0_ENCODE_ENV, env)


def as_raw_u8_host(arr: Any, what: str = "e8m0 scale") -> Any:
    out = np.asarray(arr)
    out = out.view(np.uint8) if out.dtype == np.int8 else out
    if out.dtype != np.uint8:
        raise ValueError(f"{what} must arrive as raw bytes (uint8/int8 view); got {out.dtype}.")
    return out


def e8m0_to_fp32_host_bits(u8: Any, *, ff_policy: str = "inf") -> Any:
    if ff_policy not in FF_POLICIES:
        raise ValueError(f"ff_policy must be one of {FF_POLICIES}, got {ff_policy!r}")
    raw = as_raw_u8_host(u8, "e8m0 scale")
    bits = np.where(raw == 0, np.uint32(E8M0_SUBNORMAL_F32_BITS), raw.astype(np.uint32) << np.uint32(23))
    out_bits = np.where(raw == 0xFF, np.uint32(E8M0_NAN_F32_BITS), bits) if ff_policy == "nan" else bits
    return np.asarray(out_bits, dtype=np.uint32).view(np.float32)


def e8m0_to_fp32_bits(u8: Any, *, ff_policy: str = "inf") -> Any:
    if ff_policy not in FF_POLICIES:
        raise ValueError(f"ff_policy must be one of {FF_POLICIES}, got {ff_policy!r}")
    _, jnp, lax = _jax_mods()
    arr = jnp.asarray(u8 if _is_jax(u8) else as_raw_u8_host(u8, "e8m0 scale"))
    if arr.dtype not in (jnp.int8, jnp.uint8):
        raise ValueError(f"e8m0 scale must arrive as raw bytes; got {arr.dtype}.")
    raw = lax.bitcast_convert_type(arr, jnp.uint8) if arr.dtype == jnp.int8 else arr
    if ff_policy == "nan":
        return e8m0_to_fp32(raw)
    bits = jnp.where(
        raw == jnp.uint8(0),
        jnp.uint32(E8M0_SUBNORMAL_F32_BITS),
        raw.astype(jnp.uint32) << jnp.uint32(23),
    )
    return lax.bitcast_convert_type(bits, jnp.float32)


def decode_e8m0_u8(scale_u8: Any, *, env: Optional[Mapping[str, Any]] = None) -> Any:
    b = as_raw_u8_host(scale_u8, "e8m0 scale")
    if e8m0_device_decode_enabled(env):
        return np.asarray(e8m0_to_fp32_bits(b, ff_policy="inf"), dtype=np.float32)
    return e8m0_to_fp32_host_bits(b, ff_policy="inf")


def dtype_max_reciprocal_f32(dtype_max: float) -> Any:
    val = float(dtype_max)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"dtype_max must be finite and > 0, got {dtype_max!r}")
    return np.float32(1.0 / val)


def reciprocal_scale(abs_max: Any, dtype_max: float = FP8_E4M3_MAX) -> Any:
    recip = dtype_max_reciprocal_f32(dtype_max)
    xp = _jax_mods()[1] if _is_jax(abs_max) else np
    return (xp.asarray(abs_max, dtype=xp.float32) * xp.float32(recip)).astype(xp.float32)


def safe_inverse_scale(scale: Any) -> Any:
    is_j = _is_jax(scale)
    xp = _jax_mods()[1] if is_j else np
    s = xp.asarray(scale, dtype=xp.float32)
    z = s == 0.0
    if is_j:
        return xp.where(z, xp.zeros_like(s), xp.float32(1.0) / xp.where(z, xp.float32(1.0), s))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(z, np.zeros_like(s), np.float32(1.0) / np.where(z, np.float32(1.0), s)).astype(np.float32)


def encode_ue8m0_scale_host(abs_max: Any, *, dtype_max: float = 1.0) -> Tuple[Any, Any]:
    arr = np.asarray(abs_max, dtype=np.float32)
    if np.any(np.isnan(arr)) or np.any(arr < 0.0):
        raise ValueError("encode_ue8m0_scale expects non-negative non-NaN magnitudes")
    raw = reciprocal_scale(arr, dtype_max)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        exp = np.ceil(np.log2(raw)).astype(np.float32)
        exp = np.where(np.exp2(exp) < raw, exp + np.float32(1.0), exp).astype(np.float32)
    u8 = (np.clip(exp, E8M0_MIN_EXP, E8M0_MAX_EXP).astype(np.int32) - E8M0_MIN_EXP).astype(np.uint8)
    return u8, e8m0_to_fp32_host_bits(u8, ff_policy="inf")


def quantize_block_scale_hygiene(
    tensor: Any,
    *,
    dtype_max: float = FP8_E4M3_MAX,
    block_size: Optional[int] = None,
    axis: int = -1,
    use_ue8m0: Optional[bool] = None,
    env: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, Any, Any]:
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim < 1 or np.any(np.isnan(arr)):
        raise ValueError("quantize_block_scale_hygiene expects >= 1-D non-NaN tensor")
    na = axis % arr.ndim
    dim = arr.shape[na]
    blk = dim if block_size is None else int(block_size)
    if blk <= 0 or dim % blk != 0:
        raise ValueError(f"axis {axis} size {dim} not divisible by block_size={block_size}")
    moved = np.moveaxis(arr, na, -1)
    blocked = moved.reshape(*moved.shape[:-1], dim // blk, blk)
    amax = np.max(np.abs(blocked), axis=-1, keepdims=True)
    encode_ue8 = ue8m0_encode_enabled(env) if use_ue8m0 is None else bool(use_ue8m0)
    if encode_ue8:
        sout, sval = encode_ue8m0_scale_host(amax, dtype_max=dtype_max)
    else:
        recip = reciprocal_scale(amax, dtype_max)
        sout, sval = recip, recip
    sinv = safe_inverse_scale(sval)
    scaled = np.clip((blocked * sinv).astype(np.float32), -np.float32(dtype_max), np.float32(dtype_max)).reshape(
        moved.shape
    )
    return (
        np.moveaxis(scaled, -1, na),
        np.moveaxis(np.squeeze(sout, axis=-1), -1, na),
        np.moveaxis(np.squeeze(sinv, axis=-1), -1, na),
    )


def unpack_e2m1_pairs(weight_u8pairs: Any) -> Any:
    w = as_raw_u8_host(weight_u8pairs, "e2m1 weight")
    c = np.empty(w.shape[:-1] + (w.shape[-1] * 2,), dtype=np.uint8)
    c[..., 0::2] = w & np.uint8(0x0F)
    c[..., 1::2] = (w >> np.uint8(4)) & np.uint8(0x0F)
    return c


unpack_e2m1_codes = unpack_e2m1_pairs


def pack_e2m1_pairs(codes: Any) -> Any:
    c = np.asarray(codes)
    if c.dtype != np.uint8 or c.shape[-1] % 2 != 0:
        raise ValueError(f"e2m1 codes must be uint8 with even last dim; got {c.dtype} {c.shape}.")
    return np.ascontiguousarray((c[..., 0::2] & np.uint8(0x0F)) | ((c[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)))


def pack_e2m1_kmajor(codes: Any) -> Any:
    c = np.asarray(codes)
    if c.dtype != np.uint8 or c.ndim != 2 or c.shape[0] % 2 != 0:
        raise ValueError(f"k-major codes must be 2-D uint8 with even K; got {c.dtype} {c.shape}.")
    return np.ascontiguousarray(pack_e2m1_pairs(c.T).T)


def round_to_e2m1_codes(x: Any) -> Any:
    a = np.asarray(x, dtype=np.float32)
    ax = np.abs(a)
    mag = (
        (ax > 0.25).astype(np.uint8)
        + (ax >= 0.75)
        + (ax > 1.25)
        + (ax >= 1.75)
        + (ax > 2.5)
        + (ax >= 3.5)
        + (ax > 5.0)
    ).astype(np.uint8)
    return np.where(np.signbit(a), mag | np.uint8(0x8), mag).astype(np.uint8)


def dequant_mxfp4_g32_host(
    weight_u8pairs: Any, scale_e8m0_u8: Any, *, env: Optional[Mapping[str, Any]] = None
) -> Any:
    codes = unpack_e2m1_pairs(weight_u8pairs)
    s = as_raw_u8_host(scale_e8m0_u8, "e2m1 weight scale")
    k = codes.shape[-1]
    if s.shape[-1] != k // FP4_GROUP_SIZE or (codes.ndim == 2 and s.ndim == 2 and s.shape[-2] != codes.shape[-2]):
        raise ValueError(f"scale shape {s.shape} incompatible with weight codes {codes.shape}")
    return (E2M1_CODE_VALUES_F32[codes] * np.repeat(decode_e8m0_u8(s, env=env), FP4_GROUP_SIZE, axis=-1)[..., :k]).astype(
        np.float32
    )


dequant_mxfp4_reference = dequant_mxfp4_g32_host


def dequant_mxfp4_g32(
    wq: Any,
    ws_e8m0: Any,
    *,
    packed_u8: Optional[bool] = None,
    transposed_kn: bool = False,
    out_dtype: Any = None,
    env: Optional[Mapping[str, Any]] = None,
) -> Any:
    if _is_jax(wq) or _is_jax(ws_e8m0) or out_dtype is not None or transposed_kn or packed_u8 is not None:
        return dequant_mxfp4_g32_jax(
            wq, ws_e8m0, packed_u8=packed_u8, transposed_kn=transposed_kn, out_dtype=out_dtype
        )
    return dequant_mxfp4_g32_host(wq, ws_e8m0, env=env)


def dequant_fp8_blockwise(
    weight_e4m3_u8: Any,
    scale_e8m0_u8: Any,
    block_shape: Tuple[int, int] = FP8_BLOCK_SHAPE,
    *,
    env: Optional[Mapping[str, Any]] = None,
) -> Any:
    w = as_raw_u8_host(weight_e4m3_u8, "e4m3 weight")
    s = as_raw_u8_host(scale_e8m0_u8, "e4m3 weight scale")
    if w.ndim != 2 or s.ndim != 2:
        raise ValueError(f"fp8 blockwise dequant expects 2-D; got {w.shape}/{s.shape}.")
    return dequant_blockwise_fp8(w, decode_e8m0_u8(s, env=env), block=block_shape)


def f32_to_bf16_u16(x: Any) -> Any:
    return _bf16_wire().f32_to_bf16_u16(x, preserve_special=True)


def bf16_u16_to_f32(u16: Any) -> Any:
    u = np.asarray(u16)
    if u.dtype != np.uint16:
        raise ValueError(f"bf16 raw bytes must be uint16; got {u.dtype}.")
    return _bf16_wire().bf16_u16_to_f32(u)


def validate_quantization_config(quant_config: Mapping[str, Any]) -> None:
    if quant_config is None:
        raise ValueError("quantization_config is None")
    for key, allowed in _SUPPORTED_QUANT_CONFIG.items():
        val = quant_config[key] if key in quant_config else None
        if val not in allowed:
            raise ValueError(f"quantization_config[{key!r}] = {val!r} not in {sorted(allowed)}")
    block = quant_config["weight_block_size"] if "weight_block_size" in quant_config else None
    if block is None or [int(x) for x in block] != [32, 32]:
        raise ValueError(f"quantization_config['weight_block_size'] = {block!r} != [32, 32]")


def validate_fused_gate_up_geometry(inter: int, num_lanes: int = 128) -> None:
    if (2 * inter) % (2 * num_lanes) != 0:
        raise ValueError(f"fused gate/up size_n={2 * inter} must be divisible by {2 * num_lanes}")


def convert_mxfp4(weight_u8pairs: Any, scale_e8m0_u8: Any, n: int, k: int) -> Tuple[Any, Any]:
    if k % FP4_PACK_PER_U32 != 0 or k % FP4_GROUP_SIZE != 0:
        raise ValueError(f"k={k} must be divisible by {FP4_GROUP_SIZE}")
    w = as_raw_u8_host(weight_u8pairs, "MXFP4 weight")
    s = as_raw_u8_host(scale_e8m0_u8, "MXFP4 scale")
    if (
        w.ndim not in (2, 3)
        or s.ndim != w.ndim
        or w.shape[-2:] != (n, k // 2)
        or s.shape[-2:] != (n, k // FP4_GROUP_SIZE)
    ):
        raise ValueError(f"shape mismatch: weight {w.shape}, scale {s.shape}, expected N={n}, K={k}")
    if sys.byteorder == "little":
        packed_u32 = np.ascontiguousarray(_t_last2(np.ascontiguousarray(w).view(np.uint32)))
    else:
        lead = (w.shape[0],) if w.ndim == 3 else ()
        ck = _t_last2(unpack_e2m1_codes(w)).reshape(*lead, k // FP4_PACK_PER_U32, FP4_PACK_PER_U32, n)
        shifts = (np.arange(FP4_PACK_PER_U32, dtype=np.uint32) * 4)[..., None]
        packed_u32 = np.bitwise_or.reduce(ck.astype(np.uint32) << shifts, axis=-2)
    scale_f32 = np.ascontiguousarray(decode_e8m0_u8(np.ascontiguousarray(_t_last2(s)))[..., None, :])
    return np.ascontiguousarray(packed_u32), scale_f32


@dataclass(frozen=True)
class ConvertExpertLayerResult:
    w13_packed: Any
    w13_scale_f32: Any
    w2_packed: Any
    w2_scale_f32: Any
    fuse_gate_up: bool = True

    def summary(self) -> str:
        return (
            f"ConvertExpertLayerResult(w13={self.w13_packed.shape} {self.w13_packed.dtype}, "
            f"w2={self.w2_packed.shape}, fuse={self.fuse_gate_up})"
        )


def convert_expert_layer(
    w1_weight: Any,
    w1_scale: Any,
    w3_weight: Any,
    w3_scale: Any,
    w2_weight: Any,
    w2_scale: Any,
    *,
    n_experts: int,
    inter: int,
    hidden: int,
    fuse_gate_up: bool = True,
) -> ConvertExpertLayerResult:
    if fuse_gate_up:
        validate_fused_gate_up_geometry(inter)
    for name, w, s, n_out, k_in in (
        ("w1", w1_weight, w1_scale, inter, hidden),
        ("w3", w3_weight, w3_scale, inter, hidden),
        ("w2", w2_weight, w2_scale, hidden, inter),
    ):
        if tuple(np.asarray(w).shape) != (n_experts, n_out, k_in // 2) or tuple(np.asarray(s).shape) != (
            n_experts,
            n_out,
            k_in // FP4_GROUP_SIZE,
        ):
            raise ValueError(f"{name} shape mismatch for ({n_experts}, {n_out}, {k_in})")
    w1_p, w1_s = convert_mxfp4(w1_weight, w1_scale, inter, hidden)
    w3_p, w3_s = convert_mxfp4(w3_weight, w3_scale, inter, hidden)
    w2_p, w2_s = convert_mxfp4(w2_weight, w2_scale, hidden, inter)
    if not fuse_gate_up:
        return ConvertExpertLayerResult(w1_p, w1_s, w2_p, w2_s, False)
    return ConvertExpertLayerResult(
        np.ascontiguousarray(np.concatenate([w1_p, w3_p], axis=-1)),
        np.ascontiguousarray(np.concatenate([w1_s, w3_s], axis=-1)),
        w2_p,
        w2_s,
        True,
    )


def bind_expert_layer(
    experts_raw: Mapping[str, Any], *, inter: int, hidden: int, n_experts: Optional[int] = None
) -> ConvertExpertLayerResult:
    missing = [k for k in RAW_EXPERT_KEYS if k not in experts_raw]
    if missing:
        raise ValueError(f"experts_raw missing keys {missing}")
    a = {k: as_raw_u8_host(experts_raw[k], f"experts_raw[{k!r}]") for k in RAW_EXPERT_KEYS}
    return convert_expert_layer(
        a["w1"],
        a["w1_scale"],
        a["w3"],
        a["w3_scale"],
        a["w2"],
        a["w2_scale"],
        n_experts=int(a["w1"].shape[0] if n_experts is None else n_experts),
        inter=int(inter),
        hidden=int(hidden),
        fuse_gate_up=True,
    )


def parse_clamp_limit(fuse_act: str) -> float:
    if fuse_act == UPSTREAM_CLAMP_ACT_NAME:
        return DEFAULT_SILU_CLAMP_LIMIT
    if type(fuse_act) is not str or not fuse_act.startswith(UPSTREAM_CLAMP_ACT_NAME + ":"):
        raise ValueError(f"not a clamp activation: {fuse_act!r}")
    limit = float(fuse_act[len(UPSTREAM_CLAMP_ACT_NAME) + 1 :])
    if limit <= 0.0:
        raise ValueError(f"non-positive clamp limit {limit!r}")
    return limit


def fuse_act_for_swiglu_limit(swiglu_limit: float) -> str:
    lim = float(swiglu_limit)
    if lim <= 0.0:
        return "silu"
    if lim == DEFAULT_SILU_CLAMP_LIMIT:
        return UPSTREAM_CLAMP_ACT_NAME
    return f"{UPSTREAM_CLAMP_ACT_NAME}:{lim!r}"


def requant_f32_to_block512(w_f32: Any, block: int = REQUANT_BLOCK_SIZE, *, pack: bool = True) -> Tuple[Any, Any]:
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim not in (2, 3) or w.shape[-1] % block != 0:
        raise ValueError(f"weight must be [N, K] or [E, N, K] with K % {block} == 0; got {w.shape}.")
    n, k = w.shape[-2], w.shape[-1]
    blocked = w.reshape(w.shape[:-2] + (n, k // block, block))
    scale = (np.max(np.abs(blocked), axis=-1) / np.float32(E2M1_MAX)).astype(np.float32)
    codes = round_to_e2m1_codes(
        np.clip((blocked * safe_inverse_scale(scale)[..., None]).astype(np.float32), np.float32(-E2M1_MAX), np.float32(E2M1_MAX))
    ).reshape(w.shape[:-2] + (n, k))
    ckm = np.ascontiguousarray(_t_last2(codes))
    if pack:
        packed = (
            np.stack([pack_e2m1_kmajor(ckm[i]) for i in range(ckm.shape[0])], axis=0)
            if codes.ndim == 3
            else pack_e2m1_kmajor(ckm)
        )
    else:
        packed = ckm
    return packed, np.ascontiguousarray(_t_last2(scale)[..., None, :])


def requant_mxfp4_g32_to_block512(
    weight_u8pairs: Any, scale_e8m0_u8: Any, block: int = REQUANT_BLOCK_SIZE, *, pack: bool = True
) -> Tuple[Any, Any]:
    return requant_f32_to_block512(dequant_mxfp4_g32_host(weight_u8pairs, scale_e8m0_u8), block, pack=pack)


def w4a8_moe_supported(hidden_size: int, moe_inter: int, *, use_pallas: bool = True, jax_mod: Any = None) -> bool:
    if (
        not use_pallas
        or int(hidden_size) < 256
        or int(hidden_size) % 256 != 0
        or int(moe_inter) < 256
        or int(moe_inter) % 256 != 0
    ):
        return False
    jax_m, jnp = _jax_mods()[:2] if jax_mod is None else (jax_mod, _jax_mods()[1])
    return str(jax_m.default_backend()) == "tpu" and has_native_fp4(jnp)


def quantize_moe_mxfp4_g32_chunked(w: Any, *, expert_chunk_size: int = _DEFAULT_EXPERT_CHUNK) -> Tuple[Any, Any]:
    return quantize_weight_mxfp4_g32(w, expert_chunk_size=expert_chunk_size)


def quantize_moe_w4a8_b256_chunked(
    w: Any, *, block_size: int = _DEFAULT_BLOCK_SIZE, expert_chunk_size: int = _DEFAULT_EXPERT_CHUNK
) -> Tuple[Any, Any]:
    from rtp_llm.tpu.worker.kernels.mxfp_moe import prepare_w4a8_expert_weights

    jax, jnp, lax = _jax_mods()
    w_arr = jnp.asarray(w)
    if int(w_arr.shape[1]) % int(block_size) != 0:
        raise ValueError(f"K={int(w_arr.shape[1])} must be divisible by block_size={int(block_size)}")
    return prepare_w4a8_expert_weights(
        w_arr,
        None,
        block_size=int(block_size),
        chunk_size=int(expert_chunk_size),
        cpu_pack_layout="nk",
        jax=jax,
        lax=lax,
        jnp=jnp,
    )


def _cached_sharded_quant(
    cache: Dict[Tuple[Any, ...], Any],
    mesh: Any,
    P: Any,
    arr: Any,
    orig_sp: Tuple[Any, ...],
    block_size: int,
    expert_chunk_size: int,
) -> Tuple[Any, Any]:
    from jax.sharding import NamedSharding
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    jax, _, _ = _jax_mods()
    key = (
        tuple(arr.shape),
        str(arr.dtype),
        spmd_mesh.device_ids(list(mesh.devices.flat)),
        tuple(mesh.axis_names),
        orig_sp,
        int(block_size),
        int(expert_chunk_size),
    )
    fn = cache[key] if key in cache else None
    if fn is None:
        in_sp = P(*orig_sp)
        s_sp = P(orig_sp[0], None, None, None)
        mapped = spmd_mesh.shard_map_compat(
            jax,
            lambda x: quantize_moe_w4a8_b256_chunked(
                x, block_size=block_size, expert_chunk_size=expert_chunk_size
            ),
            mesh=mesh,
            in_specs=in_sp,
            out_specs=(in_sp, s_sp),
        )
        fn = jax.jit(mapped, out_shardings=(NamedSharding(mesh, in_sp), NamedSharding(mesh, s_sp)))
        cache[key] = fn
    return fn(arr)


def quantize_moe_blk_sharded(
    engine: Any,
    mesh: Any,
    P: Any,
    w: Any,
    orig_sp: Tuple[Any, ...],
    *,
    block_size: int = _DEFAULT_BLOCK_SIZE,
    expert_chunk_size: int = _DEFAULT_EXPERT_CHUNK,
) -> Tuple[Any, Any]:
    cache = _LEAF_QUANT_CACHE if engine is None else engine._moe_w4a8_jit_cache
    return _cached_sharded_quant(cache, mesh, P, w, orig_sp, block_size, expert_chunk_size)


def quantize_sharded_moe_leaf(
    arr: Any, *, block_size: int = _DEFAULT_BLOCK_SIZE, expert_chunk_size: int = _DEFAULT_EXPERT_CHUNK
) -> Tuple[Any, Any]:
    from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding

    jax, _, _ = _jax_mods()
    sharding = arr.sharding
    if type(sharding) is NamedSharding:
        return _cached_sharded_quant(
            _LEAF_QUANT_CACHE, sharding.mesh, P, arr, tuple(sharding.spec), block_size, expert_chunk_size
        )
    if type(sharding) is SingleDeviceSharding:
        dev = next(iter(sharding.device_set))
        with jax.default_device(dev):
            return quantize_moe_w4a8_b256_chunked(arr, block_size=block_size, expert_chunk_size=expert_chunk_size)
    return quantize_moe_w4a8_b256_chunked(arr, block_size=block_size, expert_chunk_size=expert_chunk_size)


def load_quant_fn(spmd_eng: Any, cfg: Any) -> Any:
    if spmd_eng is None or bool(spmd_eng.per_layer):
        return None
    if w4a8_moe_supported(
        int(cfg.hidden_size), int(cfg.moe_intermediate_size), use_pallas=bool(spmd_eng.use_pallas)
    ):
        return quantize_sharded_moe_leaf
    return None
