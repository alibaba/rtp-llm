# SPDX-License-Identifier: Apache-2.0
"""MoE grouped-GEMM execution adapter over megablox/tokamax gmm_v2."""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp

from rtp_llm.tpu.worker.quant import tuned_v7 as gmm_contracts
from rtp_llm.tpu.worker.kernels._whl_loader import import_tokamax as _import_tokamax
from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch as _combine_dispatch
from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter as _tokamax_adapter
from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import get_packing_factor

__all__ = ["fused_moe_gmm", "fused_moe_gmm_local", "prepare_routed_inputs"]


def _gmm(
    lhs, rhs, rhs_scale, rhs_bias, group_sizes, *,
    fuse_act, out_dtype, rhs_quant_dtype, lhs_scale=None,
    use_tokamax: bool = False, multi_core: Optional[bool] = None,
):
    """One grouped GEMM (mirrors upstream ``gmm_wrapper``)."""
    is_fp4_weight = jnp.issubdtype(rhs.dtype, jnp.floating) and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    base_kw = dict(
        lhs=lhs, rhs=rhs, rhs_scale=rhs_scale, rhs_bias=rhs_bias, group_sizes=group_sizes,
        group_offset=jnp.zeros((1,), dtype=jnp.int32), zero_initialize=False, fuse_act=fuse_act,
        maybe_quantize_lhs=not is_fp4_weight, rhs_quant_dtype=rhs_quant_dtype,
    )
    if use_tokamax or lhs_scale is not None or jax.default_backend() != "tpu":
        return _tokamax_adapter.tokamax_gmm_call(
            **base_kw, lhs_scale=lhs_scale, out_dtype=out_dtype,
            use_tokamax=use_tokamax, multi_core=multi_core,
        )
    return _import_tokamax("_src.ops.gmm_v2.gmm_v2").gmm_v2(**base_kw, preferred_element_type=out_dtype)


def prepare_routed_inputs(
    hidden_states, topk_ids, topk_weights, *,
    local_num_experts: int, topk: int, skip_padded_tokens: bool = False,
):
    """JAX mirror of upstream ``prepare_routed_gmm_inputs`` (plain path)."""
    num_tokens = hidden_states.shape[0]
    if not jnp.issubdtype(jnp.asarray(topk_ids).dtype, jnp.integer):
        raise ValueError(
            f"topk_ids must be an integer id array [T, topk]; got dtype "
            f"{jnp.asarray(topk_ids).dtype} — check argument order (hidden_states, topk_ids, topk_weights)"
        )
    ids_flat, weights_flat = topk_ids.reshape(-1), topk_weights.reshape(-1)
    token_flat = jnp.arange(num_tokens, dtype=jnp.int32).repeat(topk)
    valid = (ids_flat >= 0) & (weights_flat != 0) if skip_padded_tokens else (ids_flat >= 0)
    sort_keys = jnp.where(valid, ids_flat, local_num_experts)
    rows = int(ids_flat.shape[0])
    revert_indices = token_indices_sorted = group_sizes = sorted_indices = None

    if _combine_dispatch.use_counting_sort(rows, local_num_experts):
        cs_positions, bucket_counts = _combine_dispatch.counting_sort_positions(sort_keys, local_num_experts + 1)
    else:
        cs_positions, bucket_counts = None, None
    token_bits = max(1, (num_tokens - 1).bit_length())
    packable = (local_num_experts + 1).bit_length() + token_bits < 31
    single_sort = cs_positions is None and _combine_dispatch.use_single_sort(rows, local_num_experts, topk)

    if cs_positions is not None and rows <= _combine_dispatch.counting_sort_scatter_max_rows():
        token_indices_sorted = jnp.zeros_like(token_flat).at[cs_positions].set(token_flat, unique_indices=True)
    if token_indices_sorted is None and not single_sort and (cs_positions is None or not packable):
        sorted_indices = jnp.argsort(sort_keys)

    if cs_positions is not None:
        revert_indices, group_sizes = cs_positions, bucket_counts[:local_num_experts]
    else:
        if single_sort:
            sorted_indices, revert_indices, token_indices_sorted = _combine_dispatch.single_sort_permutation(sort_keys, topk)
        else:
            revert_indices = jnp.argsort(sorted_indices)
        counted = jnp.where(valid, ids_flat, 0)
        group_sizes = (jax.nn.one_hot(counted, local_num_experts, dtype=jnp.int32) * valid[:, None].astype(jnp.int32)).sum(axis=0)

    if token_indices_sorted is None:
        if cs_positions is not None and packable:
            packed = jax.lax.sort(jnp.left_shift(sort_keys, token_bits) | token_flat, is_stable=False)
            token_indices_sorted = jnp.bitwise_and(packed, (1 << token_bits) - 1)
        else:
            token_indices_sorted = token_flat[sorted_indices]

    return (
        hidden_states[token_indices_sorted], group_sizes, revert_indices,
        weights_flat, valid.reshape(num_tokens, topk), token_indices_sorted,
    )


def _combine(gmm2_res, revert_indices, topk_weights_flat, valid_mask, *, num_tokens: int, topk: int, out_dtype):
    """Gather + masked weighted sum (f32 math, cast back at the end)."""
    rows = gmm2_res[revert_indices].astype(jnp.float32) * topk_weights_flat.astype(jnp.float32)[:, None]
    rows = rows.reshape(num_tokens, topk, gmm2_res.shape[-1])
    return jnp.where(valid_mask[:, :, None], rows, jnp.zeros_like(rows)).sum(axis=1).astype(out_dtype)


def fused_moe_gmm_local(
    hidden_states: jax.Array, w13: jax.Array, w2: jax.Array,
    w13_scale: Optional[jax.Array], w2_scale: Optional[jax.Array],
    topk_weights: jax.Array, topk_ids: jax.Array, *,
    topk: int, activation: Optional[str] = "silu", experts_start: Optional[jax.Array] = None,
    w13_bias: Optional[jax.Array] = None, w2_bias: Optional[jax.Array] = None,
    num_experts: Optional[int] = None, skip_padded_tokens: bool = False,
    rhs_quant_dtype: Optional[jnp.dtype] = None, use_tokamax: bool = False,
    multi_core: Optional[bool] = None, w13_lhs_scale: Optional[jax.Array] = None,
    w2_lhs_scale: Optional[jax.Array] = None,
) -> jax.Array:
    """Single-shard MoE grouped-GEMM body (usable inside ``shard_map`` or jitted)."""
    act_ok = (
        _tokamax_adapter.is_supported_tokamax_activation(activation)
        if use_tokamax else gmm_contracts.is_supported_activation(activation)
    )
    if not act_ok:
        raise ValueError(
            f"activation {activation!r} is not supported by the vendored gmm_v2; "
            f"accepted: {sorted(gmm_contracts.ACTIVATIONS)} (+ 'situ:...')"
        )
    num_tokens, hidden_size = hidden_states.shape
    local_num_experts = int(w13.shape[0]) if num_experts is None else int(num_experts)
    if topk_ids.shape != (num_tokens, topk) or topk_weights.shape != (num_tokens, topk):
        raise ValueError(
            f"topk_ids/topk_weights must be [{num_tokens}, {topk}]; got {topk_ids.shape} / {topk_weights.shape}"
        )

    if w13_scale is not None and w13_scale.ndim == 3:
        w13_scale = jnp.expand_dims(w13_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)
    padded_hidden = w13.shape[1] * get_packing_factor(w13.dtype, rhs_quant_dtype)

    if experts_start is not None:
        local_ids = topk_ids.astype(jnp.int32) - jnp.asarray(experts_start, dtype=jnp.int32).reshape(())
        valid = (local_ids >= 0) & (local_ids < local_num_experts)
        topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
        topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    x, group_sizes, revert_indices, topk_weights_flat, valid_mask, _ = prepare_routed_inputs(
        hidden_states, topk_ids, topk_weights,
        local_num_experts=local_num_experts, topk=topk, skip_padded_tokens=skip_padded_tokens,
    )
    x = jnp.pad(x, ((0, 0), (0, padded_hidden - hidden_size)))

    gmm1_res = _gmm(
        x, w13, w13_scale, w13_bias, group_sizes,
        fuse_act=activation, out_dtype=None, rhs_quant_dtype=rhs_quant_dtype,
        lhs_scale=w13_lhs_scale, use_tokamax=use_tokamax, multi_core=multi_core,
    )
    gmm1_res = gmm1_res[:, : w2.shape[1] * get_packing_factor(w2.dtype, rhs_quant_dtype)]
    gmm2_res = _gmm(
        gmm1_res, w2, w2_scale, w2_bias, group_sizes,
        fuse_act=None, out_dtype=hidden_states.dtype, rhs_quant_dtype=rhs_quant_dtype,
        lhs_scale=w2_lhs_scale, use_tokamax=use_tokamax, multi_core=multi_core,
    )
    sc_out = _combine_dispatch.try_sparse_core_combine(
        gmm2_res, revert_indices, topk_weights_flat, valid_mask.reshape(-1), topk=topk, num_tokens=num_tokens,
    )
    if sc_out is not None:
        return sc_out[:, :hidden_size]
    out = _combine(
        gmm2_res, revert_indices, topk_weights_flat, valid_mask,
        num_tokens=num_tokens, topk=topk, out_dtype=hidden_states.dtype,
    )
    return out[:, :hidden_size]


_fused_moe_gmm_jit = jax.jit(
    fused_moe_gmm_local,
    static_argnames=(
        "topk", "activation", "num_experts", "skip_padded_tokens",
        "rhs_quant_dtype", "use_tokamax", "multi_core",
    ),
)


def fused_moe_gmm(
    hidden_states: jax.Array, w13: jax.Array, w2: jax.Array,
    w13_scale: Optional[jax.Array], w2_scale: Optional[jax.Array],
    topk_weights: jax.Array, topk_ids: jax.Array, *,
    topk: int, activation: Optional[str] = "silu", experts_start: Optional[jax.Array] = None,
    w13_bias: Optional[jax.Array] = None, w2_bias: Optional[jax.Array] = None,
    num_experts: Optional[int] = None, skip_padded_tokens: bool = False,
    rhs_quant_dtype: Optional[jnp.dtype] = None, use_tokamax: Optional[bool] = None,
    multi_core: Optional[bool] = None, w13_lhs_scale: Optional[jax.Array] = None,
    w2_lhs_scale: Optional[jax.Array] = None,
) -> jax.Array:
    """Run one MoE layer: route -> grouped GEMM (fused act) -> combine."""
    actual_tokamax = _tokamax_adapter.gmm_tokamax_enabled() if use_tokamax is None else bool(use_tokamax)
    resolved_mc = (not _tokamax_adapter.disable_multi_core_enabled()) if multi_core is None else bool(multi_core)
    return _fused_moe_gmm_jit(
        hidden_states, w13, w2, w13_scale, w2_scale, topk_weights, topk_ids,
        topk=topk, activation=activation, experts_start=experts_start,
        w13_bias=w13_bias, w2_bias=w2_bias, num_experts=num_experts,
        skip_padded_tokens=skip_padded_tokens, rhs_quant_dtype=rhs_quant_dtype,
        use_tokamax=actual_tokamax, multi_core=resolved_mc,
        w13_lhs_scale=w13_lhs_scale, w2_lhs_scale=w2_lhs_scale,
    )
