# SPDX-License-Identifier: Apache-2.0
"""Fused conv1d + GDN/KDA megakernel facade backed by ``tokamax`` wheel."""

from typing import Any, Optional

from ...._whl_loader import import_tokamax

__all__ = ["causal_conv1d", "config", "fused_conv1d_gdn"]


def fused_conv1d_gdn(
    qkv: Any,
    b: Any,
    a: Any,
    states: Any,
    conv_weight: Any,
    conv_bias: Any,
    a_log: Any,
    dt_bias: Any,
    query_start_loc: Any,
    state_indices: Any,
    distribution: Any,
    seq_lens: Any,
    read_offsets: Any = None,
    ckpt_indices: Any = None,
    prefill_ckpt_offsets: Any = None,
    prefill_ckpt_indices: Any = None,
    *,
    read_state_indices: Any = None,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: Any = None,
    gate_lower_bound: Optional[float] = None,
    recurrent_dtype: Any = None,
    conv_dtype: Any = None,
    num_spec_tokens: int = 0,
    batched_only: bool = False,
    prefill_only: bool = False,
    zero_initialize_out: bool = True,
    compute_precision: Any = None,
    decode_tile_size: Optional[int] = None,
    mixed_tile_size: Optional[int] = None,
    max_mixed_tile_size: Optional[int] = None,
) -> Any:
    """Thin adapter over ``tokamax`` ``fused_conv1d_gdn`` preserving ``batched_only``/``prefill_only``."""
    import jax.numpy as jnp

    if batched_only and prefill_only:
        raise ValueError("batched_only and prefill_only are mutually exclusive")
    if prefill_ckpt_offsets is not None or prefill_ckpt_indices is not None:
        raise NotImplementedError(
            "prefill_ckpt_offsets/prefill_ckpt_indices are not supported by tokamax==0.0.18.dev20261116"
        )

    cfg_mod = import_tokamax("_src.ops.causal_conv1d_gated_delta_rule.config")
    wrap_mod = import_tokamax("_src.ops.causal_conv1d_gated_delta_rule.wrapper")

    eff_mode = cfg_mod.AttentionMode.GDN if attention_mode is None else attention_mode
    eff_precision = jnp.float32.dtype if compute_precision is None else compute_precision

    eff_dist = distribution
    if batched_only:
        eff_dist = jnp.stack([distribution[0], distribution[0], distribution[0]])
    elif prefill_only:
        zero = jnp.zeros_like(distribution[0])
        eff_dist = jnp.stack([zero, distribution[1], distribution[2]])

    eff_mixed = mixed_tile_size
    if eff_mixed is not None and eff_mixed > 0 and (eff_mixed & (eff_mixed - 1)):
        eff_mixed = 1 << (eff_mixed.bit_length() - 1)

    act_out_dtype = qkv.dtype
    qkv_f32 = qkv.astype(jnp.float32)
    b_f32 = b.astype(jnp.float32)
    a_f32 = a.astype(jnp.float32)

    out_states, out = wrap_mod.fused_conv1d_gdn(
        qkv_f32,
        b_f32,
        a_f32,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        eff_dist,
        seq_lens,
        read_state_indices=read_state_indices,
        read_offsets=read_offsets,
        ckpt_indices=ckpt_indices,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        attention_mode=eff_mode,
        gate_lower_bound=gate_lower_bound,
        num_spec_tokens=num_spec_tokens,
        zero_initialize_out=zero_initialize_out,
        compute_precision=eff_precision,
        recurrent_dtype=recurrent_dtype,
        conv_dtype=conv_dtype,
        decode_tile_size=decode_tile_size,
        mixed_tile_size=eff_mixed,
        max_mixed_tile_size=max_mixed_tile_size,
    )
    if out.dtype != act_out_dtype:
        out = out.astype(act_out_dtype)
    return out_states, out


def __getattr__(name: str) -> Any:
    if name == "causal_conv1d":
        return import_tokamax(
            "_src.ops.causal_conv1d_gated_delta_rule.compute_conv1d"
        ).causal_conv1d
    if name == "config":
        return import_tokamax("_src.ops.causal_conv1d_gated_delta_rule.config")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
