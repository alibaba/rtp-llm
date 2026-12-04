# SPDX-License-Identifier: Apache-2.0
"""Tokamax gmm_v2 MegaCore MoE adapter."""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Optional

import jax
import jax.numpy as jnp

from .._whl_loader import import_tokamax

TPU_GMM_TOKAMAX_ENV = "TPU_GMM_TOKAMAX"
DEFAULT_CPU_MXU_COLUMN_SIZE = 256
LHS_QUANT_BLOCK_SIZE = 512

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@dataclasses.dataclass
class _TokamaxAdapterState:
    use_tokamax: Optional[bool] = None
    disable_multi_core: Optional[bool] = None

_STATE = _TokamaxAdapterState()


def get_packing_factor(storage_dtype: jnp.dtype, quant_dtype: Optional[jnp.dtype]) -> int:
    """Return packed elements per ``storage_dtype`` container for ``quant_dtype``."""
    if quant_dtype is None or quant_dtype == storage_dtype:
        return 1
    packing_factor, remainder = divmod(jax.dtypes.itemsize_bits(storage_dtype), jax.dtypes.itemsize_bits(quant_dtype))
    if remainder != 0:
        raise ValueError(f"Storage dtype {storage_dtype} is not divisible by quant dtype {quant_dtype}")
    return packing_factor


def _parse_env_bool(env_name: str, default: bool = False) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    raise ValueError(f"{env_name}={raw!r} is invalid; expected one of 0/1/true/false/on/off")


def _default_disable_multi_core() -> bool:
    try:
        return bool(import_tokamax("_src.config").disable_multi_core_mode.value)
    except ImportError:
        return False


def disable_multi_core_enabled() -> bool:
    """Return whether multi-core GMM mode is currently disabled."""
    return _default_disable_multi_core() if _STATE.disable_multi_core is None else _STATE.disable_multi_core


def gmm_tokamax_enabled() -> bool:
    """Return whether ``TPU_GMM_TOKAMAX`` is enabled (default ``False``)."""
    return _parse_env_bool(TPU_GMM_TOKAMAX_ENV, False) if _STATE.use_tokamax is None else _STATE.use_tokamax


def configure(
    *, use_tokamax: Optional[bool] = None, disable_multi_core: Optional[bool] = None,
) -> None:
    """Explicitly configure module-level U-M5 overrides."""
    if use_tokamax is not None:
        _STATE.use_tokamax = bool(use_tokamax)
    if disable_multi_core is not None:
        _STATE.disable_multi_core = bool(disable_multi_core)


def reset_config() -> None:
    """Clear explicit overrides so env settings (default OFF) govern again."""
    _STATE.use_tokamax = _STATE.disable_multi_core = None


def parse_clamp_limit(fuse_act: str) -> float:
    """Parse clamp limit from ``'silu_and_mul_with_clamp'`` or ``'silu_and_mul_with_clamp:<limit>'``."""
    if fuse_act == "silu_and_mul_with_clamp":
        return 10.0
    if fuse_act.startswith("silu_and_mul_with_clamp:"):
        limit = float(fuse_act.split(":", 1)[1])
        if not math.isfinite(limit) or limit <= 0.0:
            raise ValueError(f"Invalid silu_and_mul_with_clamp limit: {fuse_act!r}")
        return limit
    raise ValueError(f"Expected silu_and_mul_with_clamp activation, got {fuse_act!r}")


def is_supported_tokamax_activation(act: Optional[str]) -> bool:
    """Accept standard GMM activations plus ``silu_and_mul_with_clamp:<limit>``."""
    if act is None or act in {"silu", "gelu", "gelu_tanh", "swigluoai", "silu_and_mul_with_clamp"}:
        return True
    if act.startswith("situ:"):
        return True
    if act.startswith("silu_and_mul_with_clamp:"):
        parse_clamp_limit(act)
        return True
    return False


def normalize_lhs_scale(lhs_scale: Optional[jax.Array], *, maybe_quantize_lhs: bool = True) -> Optional[jax.Array]:
    """Validate and reshape per-tensor ``lhs_scale`` to ``(1, 1)`` float32."""
    if lhs_scale is None:
        return None
    if not maybe_quantize_lhs:
        raise ValueError("lhs_scale requires maybe_quantize_lhs=True.")
    arr = jnp.asarray(lhs_scale, dtype=jnp.float32)
    if arr.size != 1 or arr.ndim > 2:
        raise ValueError(f"Only per-tensor lhs_scale of shape (1, 1) is supported, got {lhs_scale.shape}.")
    return arr.reshape((1, 1))


def compute_quant_sub_k_step(
    q_block_size: int, rhs_quant_block_size: Optional[int], *, dequantize_after_matmul: bool = True
) -> int:
    """Compute ``step_k = gcd(q_block_size, rhs_qbs)`` for sub-block K loops."""
    if dequantize_after_matmul and rhs_quant_block_size is not None:
        return math.gcd(int(q_block_size), int(rhs_quant_block_size))
    return int(q_block_size)


def _as_group_offset(group_offset: Optional[jax.Array]) -> jax.Array:
    if group_offset is None:
        return jnp.zeros((1,), dtype=jnp.int32)
    return jnp.asarray(group_offset, dtype=jnp.int32).reshape((1,))


def _mm_acc(a: jax.Array, b: jax.Array, acc_dtype: jnp.dtype) -> jax.Array:
    return jnp.matmul(
        a.astype(jnp.float32), b.astype(jnp.float32), preferred_element_type=jnp.float32
    ).astype(acc_dtype)


def unpack_rhs_weights(
    rhs: jax.Array, rhs_quant_dtype: Optional[jnp.dtype], *, transpose_rhs: bool = False
) -> jax.Array:
    """Unpack packed 4-bit RHS carriers (u32/i32 pf=8, u8/i8 pf=2) to ``[G, K, N]``."""
    pf = get_packing_factor(rhs.dtype, rhs_quant_dtype)
    if pf == 1:
        return jnp.swapaxes(rhs, 1, 2) if transpose_rhs else rhs

    q_dtype = jnp.dtype(rhs_quant_dtype)
    quant_bits = jax.dtypes.itemsize_bits(q_dtype)
    if quant_bits != 4:
        raise NotImplementedError(f"Unsupported packed element bitwidth {quant_bits} for {q_dtype}")
    u_dt = jnp.uint32 if pf == 8 else jnp.uint8
    raw = jax.lax.bitcast_convert_type(rhs, u_dt)
    shifts = jnp.arange(pf, dtype=u_dt) * u_dt(4)
    if transpose_rhs:
        nib = ((raw[:, :, :, None] >> shifts.reshape(1, 1, 1, pf)) & u_dt(0xF)).astype(jnp.uint8)
        g, n, kp, _ = nib.shape
        nib = jnp.swapaxes(nib.reshape(g, n, kp * pf), 1, 2)
    else:
        nib = ((raw[:, :, None, :] >> shifts.reshape(1, 1, pf, 1)) & u_dt(0xF)).astype(jnp.uint8)
        g, kp, _, n = nib.shape
        nib = nib.reshape(g, kp * pf, n)

    if jnp.issubdtype(q_dtype, jnp.floating) or "float" in str(q_dtype) or "e2m1" in str(q_dtype):
        return jnp.asarray(_E2M1_LUT, dtype=jnp.float32)[nib]
    nib_i32 = nib.astype(jnp.int32)
    return jnp.where(nib >= 8, nib_i32 - 16, nib_i32).astype(jnp.int8)


def _expert_matmul_col_slice(
    lhs_2d: jax.Array, rhs_g: jax.Array, rhs_scale_g: Optional[jax.Array], lhs_scale: Optional[jax.Array],
    *, col_start: int, col_end: int, rhs_qbs: int, has_rhs_scale: bool, dequant_before_matmul: bool,
    should_quantize_lhs: bool, lhs_q_dtype: Optional[jnp.dtype], acc_dtype: jnp.dtype,
    deq_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Mirror one N-partition of tokamax ``inner_kernel._matmul``."""
    size_m, size_k = lhs_2d.shape
    col_size = col_end - col_start
    rhs_slice = rhs_g[:, col_start:col_end]
    dequant_after = has_rhs_scale and not dequant_before_matmul
    if dequant_before_matmul:
        assert rhs_scale_g is not None
        rhs_deq = (
            rhs_slice.astype(deq_dtype).reshape(size_k // rhs_qbs, rhs_qbs, col_size)
            * rhs_scale_g[:, 0:1, col_start:col_end].astype(deq_dtype)
        ).reshape(size_k, col_size)
        lhs_deq = lhs_2d if lhs_2d.dtype == deq_dtype else lhs_2d.astype(deq_dtype)
        return _mm_acc(lhs_deq, rhs_deq, acc_dtype)
    if not should_quantize_lhs:
        acc_n = jnp.zeros((size_m, col_size), dtype=acc_dtype)
        step = rhs_qbs if dequant_after else size_k
        for start_k in range(0, size_k, step):
            end_k = min(size_k, start_k + step)
            blk = _mm_acc(lhs_2d[:, start_k:end_k], rhs_slice[start_k:end_k, :], acc_dtype)
            if dequant_after:
                assert rhs_scale_g is not None
                blk = blk * rhs_scale_g[start_k // rhs_qbs, 0:1, col_start:col_end].astype(acc_dtype)
            acc_n = acc_n + blk
        return acc_n
    assert lhs_q_dtype is not None
    q_bs = LHS_QUANT_BLOCK_SIZE
    step_k = compute_quant_sub_k_step(q_bs, rhs_qbs, dequantize_after_matmul=dequant_after)
    dtype_max = float(jnp.finfo(lhs_q_dtype).max if jnp.issubdtype(lhs_q_dtype, jnp.floating) else jnp.iinfo(lhs_q_dtype).max)
    use_ext_scale = lhs_scale is not None
    lhs_scale_acc = lhs_scale.astype(acc_dtype) if use_ext_scale else None
    lhs_scale_inv = (1.0 / lhs_scale_acc) if lhs_scale_acc is not None else None
    ext_const_k = use_ext_scale and lhs_scale is not None and lhs_scale.shape[-1] == 1
    acc_n = jnp.zeros((size_m, col_size), dtype=acc_dtype)
    for start_k in range(0, size_k, q_bs):
        end_k = min(size_k, start_k + q_bs)
        block_lhs, block_rhs = lhs_2d[:, start_k:end_k], rhs_slice[start_k:end_k, :]
        if use_ext_scale:
            assert lhs_scale_inv is not None
            block_lhs_q = jnp.clip(block_lhs.astype(acc_dtype) * lhs_scale_inv, -dtype_max, dtype_max).astype(lhs_q_dtype)
            block_scale = lhs_scale_acc
        else:
            block_scale = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True) / dtype_max
            block_lhs_q = (block_lhs * jnp.where(block_scale == 0, 0.0, 1.0 / block_scale)).astype(lhs_q_dtype)
        block_rhs_q = block_rhs.astype(lhs_q_dtype) if block_rhs.dtype != lhs_q_dtype else block_rhs
        block_len, block_acc = end_k - start_k, (acc_n if ext_const_k else None)
        for sub_k in range(0, block_len, step_k):
            sub_end_k = min(block_len, sub_k + step_k)
            sub_acc = _mm_acc(block_lhs_q[:, sub_k:sub_end_k], block_rhs_q[sub_k:sub_end_k, :], acc_dtype)
            if dequant_after:
                assert rhs_scale_g is not None
                sub_acc = sub_acc * rhs_scale_g[(start_k + sub_k) // rhs_qbs, 0:1, col_start:col_end].astype(acc_dtype)
            block_acc = sub_acc if block_acc is None else (block_acc + sub_acc)
        assert block_acc is not None
        if ext_const_k:
            acc_n = block_acc
        else:
            assert block_scale is not None
            acc_n = acc_n + block_acc * block_scale.astype(acc_dtype)
    if ext_const_k:
        assert lhs_scale_acc is not None
        acc_n = acc_n * lhs_scale_acc
    return acc_n


def _apply_fused_pair(gate: jax.Array, up: jax.Array, fuse_act: str) -> jax.Array:
    """Apply tokamax fused activation directly to ``(gate, up)`` halves."""
    if fuse_act == "silu":
        return jax.nn.silu(gate) * up
    if fuse_act == "gelu":
        return jax.nn.gelu(gate, approximate=False) * up
    if fuse_act == "gelu_tanh":
        return jax.nn.gelu(gate, approximate=True) * up
    if fuse_act == "swigluoai":
        g, u = jnp.clip(gate, max=7.0), jnp.clip(up, min=-7.0, max=7.0)
        return (u + 1.0) * (g * jax.nn.sigmoid(1.702 * g))
    if fuse_act == "silu_and_mul_with_clamp" or fuse_act.startswith("silu_and_mul_with_clamp:"):
        limit = parse_clamp_limit(fuse_act)
        return jax.nn.silu(jnp.clip(gate, max=limit)) * jnp.clip(up, min=-limit, max=limit)
    if fuse_act.startswith("situ:"):
        parts = fuse_act.split(":")
        beta, linear_beta = float(parts[1]), (float(parts[2]) if len(parts) > 2 else None)
        g = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
        u = linear_beta * jnp.tanh(up / linear_beta) if linear_beta is not None else up
        return g * u
    raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def gmm_v2_xla_fallback(
    lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array,
    rhs_scale: Optional[jax.Array] = None, rhs_bias: Optional[jax.Array] = None,
    group_offset: Optional[jax.Array] = None, lhs_scale: Optional[jax.Array] = None,
    partial_sum: Optional[jax.Array] = None, *,
    preferred_element_type: Optional[jnp.dtype] = None, acc_dtype: Optional[jnp.dtype] = None,
    maybe_quantize_lhs: bool = True, lhs_quant_dtype: Optional[jnp.dtype] = None,
    rhs_quant_dtype: Optional[jnp.dtype] = None, zero_initialize: bool = True,
    fuse_act: Optional[str] = None, transpose_rhs: bool = False,
    disable_multi_core: bool = False, mxu_column_size: int = DEFAULT_CPU_MXU_COLUMN_SIZE,
) -> jax.Array:
    """Pure-JAX XLA-jittable & ``shard_map``-compatible tokamax ``gmm_v2`` mirror."""
    if not is_supported_tokamax_activation(fuse_act):
        raise ValueError(f"Unsupported fuse_act: {fuse_act!r}")
    if transpose_rhs:
        if rhs_bias is not None:
            raise NotImplementedError("transpose_rhs does not support rhs_bias.")
        if fuse_act is not None:
            raise NotImplementedError("transpose_rhs does not support fuse_act.")

    lhs_scale = normalize_lhs_scale(lhs_scale, maybe_quantize_lhs=maybe_quantize_lhs)
    group_offset_arr = _as_group_offset(group_offset)
    rhs_unpacked = unpack_rhs_weights(rhs, rhs_quant_dtype, transpose_rhs=transpose_rhs)
    size_m, size_k = lhs.shape
    size_group, rhs_k, size_n = rhs_unpacked.shape
    if rhs_k != size_k:
        raise ValueError(f"LHS K={size_k} does not match unpacked RHS K={rhs_k}")
    if group_sizes.shape[0] < size_group:
        raise ValueError(f"group_sizes length {group_sizes.shape[0]} < size_group {size_group}")

    out_size_n = size_n // 2 if fuse_act is not None else size_n
    out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)

    if partial_sum is not None:
        if fuse_act is not None:
            raise NotImplementedError("partial_sum does not support fuse_act.")
        if disable_multi_core:
            raise NotImplementedError("partial_sum is not supported with disable_multi_core_mode.")
        if partial_sum.shape != (size_m, out_size_n):
            raise ValueError(f"partial_sum shape {partial_sum.shape} != ({size_m}, {out_size_n})")
        if partial_sum.dtype != out_dtype:
            raise ValueError(f"partial_sum dtype ({partial_sum.dtype}) must match output dtype ({out_dtype}).")
    has_rhs_scale = rhs_scale is not None
    eff_rhs_q_dtype = rhs_quant_dtype or (rhs.dtype if has_rhs_scale else None)
    if has_rhs_scale:
        assert rhs_scale is not None
        rhs_scale_f32 = rhs_scale.astype(jnp.float32)
        num_blocks = rhs_scale_f32.shape[1]
        if size_k % num_blocks != 0:
            raise ValueError(f"size_k={size_k} not divisible by num_blocks={num_blocks}")
        rhs_qbs = size_k // num_blocks
    else:
        rhs_scale_f32, rhs_qbs = None, size_k
    dequant_before = has_rhs_scale and (rhs_qbs < mxu_column_size)
    lhs_q_dtype: Optional[jnp.dtype] = None
    if maybe_quantize_lhs and has_rhs_scale and not dequant_before:
        if lhs_quant_dtype is not None:
            lhs_q_dtype = jnp.dtype(lhs_quant_dtype)
        elif eff_rhs_q_dtype is not None:
            q_dt = jnp.dtype(eff_rhs_q_dtype)
            is_f_or_4 = jnp.issubdtype(q_dt, jnp.floating) or jax.dtypes.itemsize_bits(q_dt) == 4
            lhs_q_dtype = jnp.dtype(jnp.float8_e4m3fn if is_f_or_4 else jnp.int8)
    if lhs_scale is not None and lhs_q_dtype is None:
        raise ValueError("lhs_scale requires lhs quantization to engage (quantized rhs with block_size >= mxu_column_size).")
    should_quantize_lhs = lhs_q_dtype is not None and (lhs_q_dtype != lhs.dtype)
    resolved_acc_dtype = jnp.dtype(
        acc_dtype if acc_dtype is not None else (jnp.bfloat16 if lhs_q_dtype is not None else jnp.float32)
    )
    rhs_bias_f32 = None if rhs_bias is None else rhs_bias.astype(jnp.float32)
    offsets = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(group_sizes.astype(jnp.int32))])
    row_iota = jnp.arange(size_m, dtype=jnp.int32)[:, None]
    g0, num_lhs_groups = group_offset_arr[0], int(group_sizes.shape[0])
    tile_n = max(1, min(128, out_size_n))
    while out_size_n % tile_n != 0 and tile_n > 1:
        tile_n //= 2
    num_n = out_size_n // tile_n

    def _compute_expert_post(g: jax.Array) -> jax.Array:
        rhs_g = rhs_unpacked[g]
        scale_g = None if rhs_scale_f32 is None else rhs_scale_f32[g]
        bias_g = None if rhs_bias_f32 is None else rhs_bias_f32[g]
        deq_dt = jnp.float32 if (out_dtype == jnp.float32 or lhs.dtype == jnp.float32) else jnp.bfloat16
        def _mm(c0: int, c1: int) -> jax.Array:
            return _expert_matmul_col_slice(
                lhs, rhs_g, scale_g, lhs_scale, col_start=c0, col_end=c1, rhs_qbs=rhs_qbs,
                has_rhs_scale=has_rhs_scale, dequant_before_matmul=dequant_before,
                should_quantize_lhs=should_quantize_lhs, lhs_q_dtype=lhs_q_dtype, acc_dtype=resolved_acc_dtype,
                deq_dtype=deq_dt,
            )
        def _run_n_tile(n_id: int) -> jax.Array:
            c0, c1 = n_id * tile_n, (n_id + 1) * tile_n
            if fuse_act is None:
                acc = jax.lax.optimization_barrier(_mm(c0, c1))
                if bias_g is not None:
                    acc = acc + bias_g[:, c0:c1].astype(acc.dtype)
                if partial_sum is not None:
                    acc = acc + partial_sum[:, c0:c1].astype(acc.dtype)
                return acc.astype(out_dtype)
            inter = out_size_n
            gate_t, up_t = jax.lax.optimization_barrier(_mm(c0, c1)), jax.lax.optimization_barrier(_mm(inter + c0, inter + c1))
            if bias_g is not None:
                b = bias_g.astype(gate_t.dtype)
                gate_t, up_t = gate_t + b[:, c0:c1], up_t + b[:, inter + c0 : inter + c1]
            return _apply_fused_pair(gate_t, up_t, fuse_act).astype(out_dtype)
        tiles = [_run_n_tile(n_id) for n_id in range(num_n)]
        return tiles[0] if num_n == 1 else jnp.concatenate(tiles, axis=1)

    init_out = (
        partial_sum.astype(out_dtype) if (partial_sum is not None and not zero_initialize)
        else jnp.zeros((size_m, out_size_n), dtype=out_dtype)
    )
    def _group_step(g: jax.Array, cur_out: jax.Array) -> jax.Array:
        global_g = g0 + g
        in_range = (global_g >= 0) & (global_g < num_lhs_groups)
        safe_g = jnp.clip(global_g, 0, num_lhs_groups - 1)
        lo, hi = jnp.where(in_range, offsets[safe_g], 0), jnp.where(in_range, offsets[safe_g + 1], 0)
        mask = (row_iota >= lo) & (row_iota < hi)
        return jax.lax.cond(
            hi > lo, lambda prev: jnp.where(mask, _compute_expert_post(g), prev), lambda prev: prev, cur_out
        )
    return jax.lax.fori_loop(0, size_group, _group_step, init_out)


def tokamax_gmm_call(
    lhs: jax.Array, rhs: jax.Array, rhs_scale: Optional[jax.Array], rhs_bias: Optional[jax.Array],
    group_sizes: jax.Array, *, group_offset: Optional[jax.Array] = None, lhs_scale: Optional[jax.Array] = None,
    partial_sum: Optional[jax.Array] = None, fuse_act: Optional[str] = None, out_dtype: Optional[jnp.dtype] = None,
    rhs_quant_dtype: Optional[jnp.dtype] = None, lhs_quant_dtype: Optional[jnp.dtype] = None,
    maybe_quantize_lhs: Optional[bool] = None, zero_initialize: bool = False, transpose_rhs: bool = False,
    use_tokamax: Optional[bool] = None, multi_core: Optional[bool] = None,
) -> jax.Array:
    """Unified grouped GEMM dispatcher for TPU (tokamax / legacy) and XLA CPU."""
    resolved_tokamax = gmm_tokamax_enabled() if use_tokamax is None else bool(use_tokamax)
    disable_mc = disable_multi_core_enabled() if multi_core is None else (not bool(multi_core))
    if maybe_quantize_lhs is None:
        is_native_fp4 = jnp.issubdtype(rhs.dtype, jnp.floating) and jax.dtypes.itemsize_bits(rhs.dtype) == 4
        maybe_quantize_lhs = not is_native_fp4
    norm_lhs_scale = normalize_lhs_scale(lhs_scale, maybe_quantize_lhs=maybe_quantize_lhs)
    group_offset_arr = _as_group_offset(group_offset)

    common = dict(
        lhs=lhs, rhs=rhs, group_sizes=group_sizes, rhs_scale=rhs_scale, rhs_bias=rhs_bias,
        group_offset=group_offset_arr, lhs_scale=norm_lhs_scale, partial_sum=partial_sum,
        preferred_element_type=out_dtype, maybe_quantize_lhs=maybe_quantize_lhs,
        lhs_quant_dtype=lhs_quant_dtype, rhs_quant_dtype=rhs_quant_dtype,
        zero_initialize=zero_initialize, transpose_rhs=transpose_rhs,
    )
    if jax.default_backend() != "tpu":
        return gmm_v2_xla_fallback(
            **common, fuse_act=fuse_act, disable_multi_core=(disable_mc if resolved_tokamax else True)
        )

    eff_disable_mc = (
        disable_mc
        if (resolved_tokamax or norm_lhs_scale is not None or partial_sum is not None or transpose_rhs)
        else (True if multi_core is None else disable_mc)
    )
    custom_clamp_limit: Optional[float] = None
    wheel_fuse_act = fuse_act
    if fuse_act is not None and fuse_act.startswith("silu_and_mul_with_clamp:"):
        parsed_limit = parse_clamp_limit(fuse_act)
        if parsed_limit == 10.0:
            wheel_fuse_act = "silu_and_mul_with_clamp"
        else:
            custom_clamp_limit, wheel_fuse_act = parsed_limit, None

    tokamax_config = import_tokamax("_src.config")
    tokamax_gmm_v2 = import_tokamax("_src.ops.gmm_v2.gmm_v2")
    with tokamax_config.disable_multi_core_mode(eff_disable_mc):
        out = tokamax_gmm_v2.gmm_v2(**common, fuse_act=wheel_fuse_act)
    if custom_clamp_limit is not None:
        half = out.shape[-1] // 2
        out = tokamax_gmm_v2.silu_and_mul_with_clamp(
            out[..., :half].astype(jnp.float32), out[..., half:].astype(jnp.float32), limit=custom_clamp_limit
        ).astype(lhs.dtype if out_dtype is None else out_dtype)
    return out


__all__ = [
    "DEFAULT_CPU_MXU_COLUMN_SIZE", "LHS_QUANT_BLOCK_SIZE", "TPU_GMM_TOKAMAX_ENV",
    "compute_quant_sub_k_step", "configure", "disable_multi_core_enabled",
    "gmm_tokamax_enabled", "gmm_v2_xla_fallback", "is_supported_tokamax_activation",
    "normalize_lhs_scale", "reset_config", "tokamax_gmm_call", "unpack_rhs_weights",
]
