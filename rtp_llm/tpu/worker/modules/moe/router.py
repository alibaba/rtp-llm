# -*- coding: utf-8 -*-
"""Unified MoE routing primitives (zero top-level jax/torch/numpy imports)."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

__all__ = [
    "ROUTE_NORM_EPS", "ROUTER_TOPK_CHOICES", "ROUTER_TOPK_CONFIG_KEY", "SCORE_FUNCS",
    "SOFTPLUS_THRESHOLD", "noaux_group_topk", "route_noaux_bias_topk",
    "route_softmax_topk", "router_topk_impl",
]

ROUTE_NORM_EPS, SOFTPLUS_THRESHOLD = 1e-12, 20.0
SCORE_FUNCS: Tuple[str, ...] = ("softmax", "sigmoid", "sqrtsoftplus")
ROUTER_TOPK_CONFIG_KEY, ROUTER_TOPK_CHOICES = "router_topk", ("sort", "rowmax", "pallas")


def router_topk_impl(cfg_map: Optional[Mapping[str, Any]] = None) -> str:
    """Resolve router top-k implementation from config (default ``sort``)."""
    raw = None if cfg_map is None else cfg_map.get(ROUTER_TOPK_CONFIG_KEY)
    if raw is None or (type(raw) is str and not raw.strip()):
        return "sort"
    val = raw.strip().lower() if type(raw) is str else raw
    if type(val) is bool or val not in ROUTER_TOPK_CHOICES:
        raise ValueError(f"router_topk {raw!r} unsupported; accepted: {list(ROUTER_TOPK_CHOICES)}")
    return str(val)


def _select_topk_2d(scores_f32: Any, k: int, *, topk_impl: Optional[str], jax: Any, lax: Any) -> Tuple[Any, Any]:
    rows, n_exp, kk, on_tpu = int(scores_f32.shape[0]), int(scores_f32.shape[1]), int(k), str(jax.default_backend()) == "tpu"
    impl = topk_impl if topk_impl is not None else ("pallas" if (on_tpu and rows >= 8 and (n_exp % 128) == 0) else ("rowmax" if (on_tpu and kk <= n_exp) else "sort"))
    if impl == "pallas":
        if on_tpu and rows >= 8 and (n_exp % 128) == 0:
            try:
                from rtp_llm.tpu.worker.kernels.router import select as router_select
                return router_select(scores_f32, kk)
            except ImportError:
                pass
        impl = "rowmax" if on_tpu else "sort"
    if impl == "rowmax":
        try:
            from rtp_llm.tpu.worker.kernels.router import rowmax_topk
            return rowmax_topk(scores_f32, kk)
        except ImportError:
            from rtp_llm.tpu.worker.kernels.moe_router_noaux import rowmax_select_noaux
            return rowmax_select_noaux(scores_f32, topk=kk)
    if impl == "sort":
        return lax.top_k(scores_f32, kk)
    raise ValueError(f"topk_impl {topk_impl!r} unsupported; accepted: {list(ROUTER_TOPK_CHOICES)}")


def _project_gate_logits(x: Any, gate_weight: Any, *, high_precision: bool, pin: bool, jax: Any, jnp: Any, lax: Any) -> Any:
    xj, w, f32 = jnp.asarray(x), jnp.asarray(gate_weight), jnp.float32
    if xj.ndim != 2 or w.ndim != 2 or int(w.shape[1]) != int(xj.shape[1]):
        raise ValueError(f"x/gate_weight shape mismatch: {tuple(xj.shape)} vs {tuple(w.shape)}")
    if high_precision:
        logits = jnp.matmul(xj.astype(f32), w.astype(f32).T, precision=lax.Precision.HIGHEST)
    elif str(jax.default_backend()) == "tpu" and xj.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16:
        logits = lax.dot_general(xj, w, (((1,), (1,)), ((), ())), preferred_element_type=f32)
    else:
        logits = lax.dot_general(xj.astype(f32), w.astype(f32), (((1,), (1,)), ((), ())), preferred_element_type=f32)
    if pin:
        from rtp_llm.tpu.worker.modules.base.norms import pin_bf16
        logits = pin_bf16(logits, True, jnp=jnp, lax=lax)
    return logits.astype(f32)


def route_softmax_topk(
    logits: Any, topk: int, *, renorm: bool = True, pre_softmax: bool = False, topk_impl: Optional[str] = None,
    gate_weight: Any = None, norm_eps: float = 1e-20, jnp: Any = None, lax: Any = None, jax: Any = None,
) -> Tuple[Any, Any]:
    """Select top-k experts with softmax routing returning ``(topk_weights f32, topk_ids i32)``."""
    if jax is None:
        import jax
    if jnp is None:
        import jax.numpy as jnp
    lax, f32 = (jax.lax if lax is None else lax), jnp.float32
    lg_f = _project_gate_logits(logits, gate_weight, high_precision=pre_softmax, pin=False, jax=jax, jnp=jnp, lax=lax) if gate_weight is not None else jnp.asarray(logits, f32)
    if lg_f.ndim != 2:
        raise ValueError(f"logits must be 2D [tokens, experts], got {tuple(lg_f.shape)}")
    kk, n_exp = int(topk), int(lg_f.shape[1])
    if not 1 <= kk <= n_exp:
        raise ValueError(f"topk={kk} out of range [1, {n_exp}]")
    if pre_softmax:
        ex = jnp.exp(lg_f - jnp.max(lg_f, axis=-1, keepdims=True))
        top_w, top_ids = _select_topk_2d(ex / jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), f32(norm_eps)), kk, topk_impl=topk_impl, jax=jax, lax=lax)
        top_w = top_w.astype(f32)
        if renorm:
            top_w = top_w / jnp.maximum(jnp.sum(top_w, axis=-1, keepdims=True), f32(max(float(norm_eps), ROUTE_NORM_EPS)))
        return top_w, top_ids.astype(jnp.int32)
    top_l, top_ids = _select_topk_2d(lg_f, kk, topk_impl=topk_impl, jax=jax, lax=lax)
    tl = top_l.astype(f32)
    ex, eps_f = jnp.exp(tl - jnp.max(tl, axis=-1, keepdims=True)), f32(norm_eps)
    topk_w = ex / jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), eps_f)
    if renorm:
        topk_w = topk_w / jnp.maximum(jnp.sum(topk_w, axis=-1, keepdims=True), eps_f)
    return topk_w, top_ids.astype(jnp.int32)


def _apply_score_func_jax(logits_f32: Any, score_func: str, jax: Any, jnp: Any) -> Any:
    if score_func == "sqrtsoftplus":
        thr = jnp.float32(SOFTPLUS_THRESHOLD)
        return jnp.sqrt(jnp.where(logits_f32 > thr, logits_f32, jnp.log1p(jnp.exp(jnp.minimum(logits_f32, thr)))))
    if score_func == "sigmoid":
        return jax.nn.sigmoid(logits_f32)
    if score_func == "softmax":
        return jax.nn.softmax(logits_f32, axis=-1)
    raise ValueError(f"score_func {score_func!r} unsupported; accepted: {list(SCORE_FUNCS)}")


def route_noaux_bias_topk(
    x_or_logits: Any, gate_weight: Any = None, gate_bias: Any = None, *, topk: int, route_scale: float = 1.0,
    score_func: str = "sigmoid", norm_topk_prob: bool = True, norm_eps: float = ROUTE_NORM_EPS, topk_impl: str = "sort",
    pin: bool = False, gate_bias_vl: Any = None, image_mask: Any = None, nonfinite_uniform_fallback: bool = True,
    valid_mask: Any = None, return_ids_first: bool = True,
) -> Tuple[Any, Any]:
    """Bias-assisted noaux MoE router supporting ``sigmoid``/``sqrtsoftplus``/``softmax`` + optional VL bias."""
    if topk_impl not in ROUTER_TOPK_CHOICES:
        raise ValueError(f"topk_impl {topk_impl!r} unsupported; accepted: {list(ROUTER_TOPK_CHOICES)}")
    if score_func not in SCORE_FUNCS:
        raise ValueError(f"score_func {score_func!r} unsupported; accepted: {list(SCORE_FUNCS)}")
    import jax, jax.numpy as jnp
    f32 = jnp.float32
    if gate_weight is not None:
        raw_logits = _project_gate_logits(x_or_logits, gate_weight, high_precision=False, pin=pin, jax=jax, jnp=jnp, lax=jax.lax)
    else:
        raw_logits = jnp.asarray(x_or_logits, f32)
        if pin:
            from rtp_llm.tpu.worker.modules.base.norms import pin_bf16
            raw_logits = pin_bf16(raw_logits, True, jnp=jnp, lax=jax.lax)
    if raw_logits.ndim != 2:
        raise ValueError(f"router logits must be 2D [tokens, experts], got {tuple(raw_logits.shape)}")
    n_tok, n_exp, kk = int(raw_logits.shape[0]), int(raw_logits.shape[1]), int(topk)
    if not 1 <= kk <= n_exp:
        raise ValueError(f"topk={kk} out of range [1, {n_exp}]")
    scores = _apply_score_func_jax(raw_logits, score_func, jax, jnp)
    bias = jnp.zeros((n_exp,), f32) if gate_bias is None else jnp.asarray(gate_bias, f32).reshape(-1)
    if int(bias.shape[0]) != n_exp:
        raise ValueError(f"gate_bias {tuple(bias.shape)} != [n_experts={n_exp}]")
    bias_vl = None if gate_bias_vl is None else jnp.asarray(gate_bias_vl, f32).reshape(-1)
    if bias_vl is not None and int(bias_vl.shape[0]) != n_exp:
        raise ValueError(f"gate_bias_vl {tuple(bias_vl.shape)} != [n_experts={n_exp}]")
    img_m = jnp.asarray(image_mask, jnp.bool_).reshape(-1) if (bias_vl is not None and image_mask is not None) else None
    if img_m is not None and int(img_m.shape[0]) != n_tok:
        raise ValueError(f"image_mask {tuple(img_m.shape)} != [n_tokens={n_tok}]")
    biased = scores + (jnp.where(img_m[:, None], bias_vl[None], bias[None]) if img_m is not None else bias[None])
    _, ids = _select_topk_2d(jnp.nan_to_num(biased, nan=-jnp.inf, posinf=-jnp.inf, neginf=-jnp.inf), kk, topk_impl=topk_impl, jax=jax, lax=jax.lax)
    ids = ids.astype(jnp.int32)
    weights = jnp.take_along_axis(scores, ids, axis=1)
    if bool(norm_topk_prob) and score_func != "softmax":
        weights = weights / (jnp.sum(weights, axis=1, keepdims=True) + f32(norm_eps))
    weights = (weights * f32(route_scale)).astype(f32)
    if nonfinite_uniform_fallback:
        weights = jnp.where(jnp.all(jnp.isfinite(biased), axis=1)[:, None], weights, jnp.full_like(weights, f32(float(route_scale) / float(kk))))
    if valid_mask is not None:
        vm = jnp.asarray(valid_mask, dtype=jnp.bool_).reshape(n_tok, 1)
        weights, ids = jnp.where(vm, weights, f32(0.0)), jnp.where(vm, ids, jnp.int32(-1))
    return (ids, weights) if return_ids_first else (weights, ids)


def noaux_group_topk(
    logits: Any, topk: int, *, gate_bias: Optional[Any] = None, num_expert_group: int = 1, topk_group: Optional[int] = None,
    route_scale: float = 1.0, scoring_fn: str = "sigmoid", renormalize: bool = True, norm_eps: float = 0.0,
    pad_to_expert0: bool = False, valid_token_mask: Optional[Any] = None, num_valid_tokens: Optional[Any] = None,
    use_pallas: Optional[bool] = None, gate_weight: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Group-limited noaux MoE routing delegating to ``worker.kernels.moe_router_noaux``."""
    import jax, jax.numpy as jnp
    from rtp_llm.tpu.worker.kernels import moe_router_noaux as mrn
    gating = _project_gate_logits(logits, gate_weight, high_precision=False, pin=False, jax=jax, jnp=jnp, lax=jax.lax) if gate_weight is not None else jnp.asarray(logits, jnp.float32)
    return mrn.select_experts_noaux(
        gating, topk=int(topk), renormalize=bool(renormalize), scoring_fn=str(scoring_fn),
        expert_score_correction_bias=gate_bias, num_valid_tokens=num_valid_tokens, valid_token_mask=valid_token_mask,
        pad_to_expert0=bool(pad_to_expert0), routed_scaling_factor=float(route_scale), norm_eps=float(norm_eps),
        num_expert_group=int(num_expert_group), topk_group=(None if topk_group is None else int(topk_group)), use_pallas=use_pallas,
    )
