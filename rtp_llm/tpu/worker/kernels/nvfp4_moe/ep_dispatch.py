# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 g16 EP dispatchers (``ragged_a2a_schedule_and_dispatch`` + ``tokamax_gmm_call``)."""

from __future__ import annotations

from typing import Any

from rtp_llm.tpu.worker.kernels.moe_dispatch import ragged_a2a_schedule_and_dispatch

from .kernels import nvfp4_moe_ffn

__all__ = [
    "nvfp4_ep_moe_forward",
]


def nvfp4_ep_moe_forward(
    x_local: Any,
    topk_w: Any,
    topk_ids: Any,
    w13: Any,
    s13: Any,
    w2: Any,
    s2: Any,
    *,
    ep_axis: str = "b",
    ep_size: int = 1,
    activation: str = "silu",
    sharded_tokens: bool = True,
) -> Any:
    """EP NVFP4 g16 routed-MoE forward across CPU-JAX (all_gather/psum_scatter) & TPU (compacted ragged_a2a)."""
    import jax
    import jax.lax as lax
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    if int(x_local.shape[0]) == 0:
        return jnp.zeros(x_local.shape, dtype=jnp.float32)

    if (
        str(jax.default_backend()) == "tpu"
        and sharded_tokens
        and ep_moe._has_ragged_a2a(jax)
        and int(ep_size) > 1
    ):
        e_loc = int(w13.shape[0])
        return ragged_a2a_schedule_and_dispatch(
            jnp.asarray(x_local, dtype=jnp.bfloat16),
            topk_ids,
            topk_w,
            e_loc,
            lambda x_s, _xs, gs: nvfp4_moe_ffn(
                x_s, w13, s13, w2, s2, gs, activation=activation, out_dtype=jnp.bfloat16
            ),
            ep_axis=ep_axis,
            wire_dtype=jnp.bfloat16,
            out_dtype=jnp.float32,
            schedule_fn=ep_moe.ragged_a2a_schedule,
        )

    e_loc = int(w13.shape[0])
    h_dim = int(x_local.shape[-1])
    topk = int(topk_ids.shape[1])

    def _run_local(h_all: Any, w_all: Any, id_all: Any, rank_idx: Any) -> Any:
        t_all = int(h_all.shape[0])
        start_e = jnp.asarray(rank_idx, dtype=jnp.int32) * jnp.int32(e_loc)
        flat_eid = id_all.reshape(-1)
        flat_wt = w_all.astype(jnp.float32).reshape(-1)
        flat_tok = jnp.repeat(jnp.arange(t_all, dtype=jnp.int32), topk)
        is_local = (flat_eid >= start_e) & (flat_eid < start_e + e_loc)
        local_eid = jnp.where(is_local, flat_eid - start_e, jnp.int32(e_loc))
        order = jnp.argsort(local_eid, stable=True)
        sorted_tok = flat_tok[order]
        sorted_wt = flat_wt[order]
        sorted_keep = is_local[order]
        group_sizes = jnp.bincount(local_eid, length=e_loc + 1)[:e_loc].astype(jnp.int32)
        y_sorted = nvfp4_moe_ffn(
            h_all[sorted_tok], w13, s13, w2, s2, group_sizes,
            activation=activation, out_dtype=jnp.float32,
        )
        y_masked = jnp.where(sorted_keep[:, None], y_sorted * sorted_wt[:, None], jnp.float32(0.0))
        return jnp.zeros((t_all, h_dim), dtype=jnp.float32).at[sorted_tok].add(y_masked)

    if int(ep_size) <= 1:
        return _run_local(x_local, topk_w, topk_ids, jnp.int32(0))

    if sharded_tokens:
        from rtp_llm.tpu.worker.runtime import spmd_mesh

        return spmd_mesh.ep_moe_allgather_psum_scatter(
            x_local, topk_w, topk_ids, _run_local, ep_axis
        )
    return lax.psum(_run_local(x_local, topk_w, topk_ids, lax.axis_index(ep_axis)), ep_axis)
