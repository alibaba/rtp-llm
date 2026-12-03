# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 g16 EP prefill/decode dispatchers (BF16 ICI activations + local NVFP4 GMM)."""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from .kernels import nvfp4_moe_ffn

__all__ = [
    "ep_nvfp4_moe_decode",
    "ep_nvfp4_moe_prefill",
    "nvfp4_ep_moe_forward",
]


def _ragged_a2a_nvfp4(
    m_in: Any,
    topk_w: Any,
    topk_ids: Any,
    w13: Any,
    s13: Any,
    w2: Any,
    s2: Any,
    *,
    ep_axis: str,
    activation: str = "silu",
) -> Any:
    import jax.lax as lax
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    e_loc = int(w13.shape[0])
    t_loc, h_dim = int(m_in.shape[0]), int(m_in.shape[1])
    if t_loc == 0:
        return jnp.zeros(m_in.shape, dtype=jnp.float32)
    topk = int(topk_ids.shape[1])
    n_pair = t_loc * topk
    (
        _order, s_eid, s_tok, s_wt, n_ranks,
        send_sz, in_off, out_off, recv_sz, recv_off, back_off,
    ) = ep_moe.ragged_a2a_schedule(jnp, lax, topk_ids, topk_w, e_loc=e_loc, ep_axis=ep_axis)

    x_bf16 = jnp.asarray(m_in, dtype=jnp.bfloat16)
    s_x = x_bf16[s_tok]
    buf_cap = n_ranks * n_pair
    recv_x = lax.ragged_all_to_all(
        s_x, jnp.zeros((buf_cap, h_dim), dtype=jnp.bfloat16),
        in_off, send_sz, out_off, recv_sz, axis_name=ep_axis,
    )
    recv_eid = lax.ragged_all_to_all(
        s_eid, jnp.zeros((buf_cap,), dtype=jnp.int32),
        in_off, send_sz, out_off, recv_sz, axis_name=ep_axis,
    )
    valid_r = jnp.arange(buf_cap, dtype=jnp.int32) < jnp.sum(recv_sz)
    sort_key = jnp.where(valid_r, recv_eid, jnp.int32(e_loc))
    r_order = jnp.argsort(sort_key, stable=True)
    group_sizes = jnp.bincount(sort_key, length=e_loc + 1)[:e_loc].astype(jnp.int32)

    y_sorted = nvfp4_moe_ffn(
        recv_x[r_order], w13, s13, w2, s2, group_sizes,
        activation=activation, out_dtype=jnp.bfloat16,
    )
    y_recv = jnp.zeros((buf_cap, h_dim), dtype=jnp.bfloat16).at[r_order].set(y_sorted)
    y_back = lax.ragged_all_to_all(
        y_recv, jnp.zeros((n_pair, h_dim), dtype=jnp.bfloat16),
        recv_off, recv_sz, back_off, send_sz, axis_name=ep_axis,
    )
    y_weighted = y_back.astype(jnp.float32) * s_wt[:, None]
    return jnp.zeros((t_loc, h_dim), dtype=jnp.float32).at[s_tok].add(y_weighted)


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
    """EP NVFP4 g16 routed-MoE forward across CPU-JAX (all_gather/psum_scatter) & TPU (ragged_a2a)."""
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
        return _ragged_a2a_nvfp4(
            x_local, topk_w, topk_ids, w13, s13, w2, s2,
            ep_axis=ep_axis, activation=activation,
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
        lhs_sorted = h_all[sorted_tok]
        y_sorted = nvfp4_moe_ffn(
            lhs_sorted, w13, s13, w2, s2, group_sizes,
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


def _default_shared_mlp(
    jnp: Any,
    lax: Any,
    m_in: Any,
    moe_w: Any,
    *,
    is_tpu: bool,
    shared_inter: Optional[int] = None,
    fp8_shared_gu: Optional[Any] = None,
    fp8_shared_down: Optional[Any] = None,
) -> Any:
    if moe_w is None or moe_w.shared is None:
        return None
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    sh_g, sh_u, sh_d = moe_w.shared
    i_s = int(shared_inter) if shared_inter is not None else int(sh_g.shape[0])
    if fp8_shared_gu is not None and is_tpu:
        w_sgu, s_sgu = fp8_shared_gu[0], fp8_shared_gu[1]
    else:
        w_sgu, s_sgu = (sh_g, sh_u), None
    if fp8_shared_down is not None and is_tpu:
        w_sd, s_sd = fp8_shared_down[0], fp8_shared_down[1]
    else:
        w_sd, s_sd = sh_d, None
    return ep_moe.shared_expert_swiglu_decode(
        m_in,
        w_sgu,
        s_sgu,
        w_sd,
        s_sd,
        shared_gate_w=moe_w.shared_gate,
        i_s=i_s,
        w_is_nk=True,
        jnp=jnp,
        lax=lax,
    )


def ep_nvfp4_moe_prefill(
    jnp: Any,
    lax: Any,
    cfg: Any,
    moe_w: Any,
    w13: Any,
    w2: Any,
    s13: Any,
    s2: Any,
    m_in: Any,
    *,
    ep_axis: str,
    ep_size: int,
    sharded_tokens: bool = True,
    fp8_shared_gu: Optional[Any] = None,
    fp8_shared_down: Optional[Any] = None,
    activation: str = "silu",
    topk: Optional[int] = None,
    shared_inter: Optional[int] = None,
    route_fn: Optional[Callable[[Any], Tuple[Any, Any]]] = None,
    shared_fn: Optional[Callable[[Any], Any]] = None,
) -> Any:
    """Model-agnostic EP MoE prefill/decode dispatcher for ModelOpt NVFP4 g16 routed experts.

    Accepts either model-agnostic ``route_fn`` / ``shared_fn`` callbacks or typed
    ``(cfg, moe_w)`` exposing ``.gate`` (plus optional ``.shared`` and ``.shared_gate``).
    """
    import jax

    if route_fn is not None:
        topk_w, topk_ids = route_fn(m_in)
    else:
        from rtp_llm.tpu.worker.modules.base import linear as lin_mod
        from rtp_llm.tpu.worker.modules.moe import router as moe_router

        k_eff = int(topk) if topk is not None else int(cfg.num_experts_per_tok)
        logits = lin_mod.bf16_dot(m_in, moe_w.gate, lax=lax, jnp=jnp).astype(jnp.float32)
        topk_w, topk_ids = moe_router.route_softmax_topk(
            logits, k_eff, renorm=True, pre_softmax=False, jnp=jnp, lax=lax, jax=jax
        )

    if shared_fn is not None:
        sh_out = shared_fn(m_in)
    else:
        eff_sh_inter: Optional[int] = (
            int(shared_inter)
            if shared_inter is not None
            else (int(cfg.shared_expert_intermediate_size) if cfg is not None else None)
        )
        sh_out = _default_shared_mlp(
            jnp,
            lax,
            m_in,
            moe_w,
            is_tpu=(str(jax.default_backend()) == "tpu"),
            shared_inter=eff_sh_inter,
            fp8_shared_gu=fp8_shared_gu,
            fp8_shared_down=fp8_shared_down,
        )

    routed = nvfp4_ep_moe_forward(
        m_in,
        topk_w,
        topk_ids,
        w13,
        s13,
        w2,
        s2,
        ep_axis=ep_axis,
        ep_size=ep_size,
        activation=activation,
        sharded_tokens=sharded_tokens,
    )
    routed_f32 = routed.astype(jnp.float32)
    if sh_out is None:
        return routed_f32
    return (routed_f32 + sh_out.astype(jnp.float32)).astype(jnp.float32)


ep_nvfp4_moe_decode = ep_nvfp4_moe_prefill
