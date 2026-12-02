# SPDX-License-Identifier: Apache-2.0
"""Split-table NoAux MoE router top-k (Pallas + pure-JAX CPU fallback, U-M2)."""

from __future__ import annotations

import dataclasses
import functools
import os
from typing import Any, Optional, Tuple

TPU_ROUTER_NOAUX_PALLAS_ENV = "TPU_ROUTER_NOAUX_PALLAS"
TPU_ROUTER_APPROX_TOPK_ENV = "TPU_ROUTER_APPROX_TOPK"
MOE_APPROX_TOPK_ENV = "MOE_APPROX_TOPK"
MOE_APPROX_TOPK_RECALL_ENV = "MOE_APPROX_TOPK_RECALL_TARGET"

NEG = -3.0e38
DEFAULT_BLOCK_ROWS = 256
SOFTPLUS_THRESHOLD = 20.0
DEFAULT_APPROX_RECALL_TARGET = 0.9
SCORE_FUNCS = ("sigmoid", "softmax", "sqrtsoftplus", "none", "identity")

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})


@dataclasses.dataclass
class _RouterState:
    use_pallas: Optional[bool] = None
    approx_topk: Optional[bool] = None
    approx_recall: Optional[float] = None

_STATE = _RouterState()


@functools.lru_cache(maxsize=1)
def _jax_mods() -> Tuple[Any, Any, Any]:
    import jax as _jax
    import jax.numpy as _jnp
    from jax.experimental import pallas as _pl

    return _jax, _jnp, _pl


def _parse_env_bool(env_name: str, default: bool = False) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    raise ValueError(f"{env_name}={raw!r} invalid; expected 0/1/true/false/on/off")


def router_noaux_pallas_enabled() -> bool:
    """Return whether ``TPU_ROUTER_NOAUX_PALLAS`` is enabled (default ``False``)."""
    if _STATE.use_pallas is not None:
        return _STATE.use_pallas
    return _parse_env_bool(TPU_ROUTER_NOAUX_PALLAS_ENV, default=False)


def approx_topk_enabled() -> bool:
    """Return whether ``approx_max_k`` routing is enabled (default ``False``)."""
    if _STATE.approx_topk is not None:
        return _STATE.approx_topk
    if os.environ.get(TPU_ROUTER_APPROX_TOPK_ENV) is not None:
        return _parse_env_bool(TPU_ROUTER_APPROX_TOPK_ENV, default=False)
    return _parse_env_bool(MOE_APPROX_TOPK_ENV, default=False)


def approx_topk_recall_target() -> float:
    """Return recall target for ``jax.lax.approx_max_k`` (default ``0.9``)."""
    if _STATE.approx_recall is not None:
        return _STATE.approx_recall
    raw = os.environ.get(MOE_APPROX_TOPK_RECALL_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_APPROX_RECALL_TARGET
    val = float(raw)
    if not (0.0 < val <= 1.0):
        raise ValueError(f"{MOE_APPROX_TOPK_RECALL_ENV} must be in (0, 1], got {val}")
    return val


def configure(
    *, use_pallas: Optional[bool] = None, approx_topk: Optional[bool] = None,
    approx_recall_target: Optional[float] = None,
) -> None:
    """Set explicit module-level U-M2 router overrides."""
    if use_pallas is not None:
        _STATE.use_pallas = bool(use_pallas)
    if approx_topk is not None:
        _STATE.approx_topk = bool(approx_topk)
    if approx_recall_target is not None:
        val = float(approx_recall_target)
        if not (0.0 < val <= 1.0):
            raise ValueError(f"approx_recall_target must be in (0, 1], got {val}")
        _STATE.approx_recall = val


def reset_config() -> None:
    """Clear explicit overrides so env settings (default OFF) govern again."""
    _STATE.use_pallas = _STATE.approx_topk = _STATE.approx_recall = None


def _validate_scores(scores: Any, topk: int, weight_scores: Optional[Any]) -> Tuple[int, int]:
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D [rows, experts], got {scores.shape}")
    rows, n_experts = int(scores.shape[0]), int(scores.shape[1])
    if not (1 <= int(topk) <= n_experts):
        raise ValueError(f"topk={topk} must be in [1, {n_experts}]")
    if weight_scores is not None and weight_scores.shape != scores.shape:
        raise ValueError(f"weight_scores {weight_scores.shape} != scores {scores.shape}")
    return rows, n_experts


def _select_kernel(x_ref, w_ref, i_ref, *, topk: int, n: int, v_ref=None) -> None:
    """One block of rows: repeated max-and-mask with optional second weight table."""
    jax, jnp, _ = _jax_mods()
    x = jnp.where(x_ref[...] > NEG, x_ref[...], NEG)
    masked = jnp.finfo(x.dtype).min
    v = None if v_ref is None else v_ref[...]
    iota = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    for j in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(x == m, iota, n - 1), axis=1)
        picked = iota == idx[:, None]
        w_ref[:, j] = m[:, 0] if v is None else jnp.sum(jnp.where(picked, v, 0.0), axis=1)
        i_ref[:, j] = idx.astype(jnp.int32)
        x = jnp.where(picked, masked, x)


def _select_kernel_split(x_ref, v_ref, w_ref, i_ref, *, topk: int, n: int) -> None:
    _select_kernel(x_ref, w_ref, i_ref, topk=topk, n=n, v_ref=v_ref)


def pallas_select_noaux(
    scores: Any, topk: int = 8, *, block_rows: int = DEFAULT_BLOCK_ROWS, weight_scores: Optional[Any] = None,
    interpret: bool = False,
) -> Tuple[Any, Any]:
    """In-VMEM Pallas top-k selector with optional split ``weight_scores`` table."""
    jax, jnp, pl = _jax_mods()
    rows, n_experts = _validate_scores(scores, topk, weight_scores)
    scores_f32 = scores.astype(jnp.float32)
    weights_f32 = None if weight_scores is None else weight_scores.astype(jnp.float32)

    min_blk = 1 if interpret else 8
    target_blk = min(int(block_rows), rows) if rows >= min_blk else min_blk
    if not interpret and target_blk % 8 != 0:
        target_blk = ((target_blk + 7) // 8) * 8
    eff_block = max(min_blk, target_blk)
    padded_rows = ((rows + eff_block - 1) // eff_block) * eff_block
    pad_r = padded_rows - rows
    if pad_r > 0:
        scores_f32 = jnp.pad(scores_f32, ((0, pad_r), (0, 0)), constant_values=NEG)
        if weights_f32 is not None:
            weights_f32 = jnp.pad(weights_f32, ((0, pad_r), (0, 0)), constant_values=0.0)

    in_spec = pl.BlockSpec((eff_block, n_experts), lambda i: (i, 0))
    out_spec = pl.BlockSpec((eff_block, topk), lambda i: (i, 0))
    out_shapes = [
        jax.ShapeDtypeStruct((padded_rows, topk), jnp.float32), jax.ShapeDtypeStruct((padded_rows, topk), jnp.int32),
    ]
    kernel = _select_kernel if weights_f32 is None else _select_kernel_split
    operands = (scores_f32,) if weights_f32 is None else (scores_f32, weights_f32)
    w_out, i_out = pl.pallas_call(
        functools.partial(kernel, topk=int(topk), n=n_experts), grid=(padded_rows // eff_block,),
        in_specs=[in_spec] * len(operands), out_specs=[out_spec, out_spec], out_shape=out_shapes, interpret=interpret,
    )(*operands)
    return w_out[:rows], i_out[:rows]


def rowmax_select_noaux(scores: Any, topk: int = 8, *, weight_scores: Optional[Any] = None) -> Tuple[Any, Any]:
    """Pure-JAX sort-free top-k selector (exact CPU / auto-SPMD twin of Pallas)."""
    jax, jnp, _ = _jax_mods()
    _rows, n_experts = _validate_scores(scores, topk, weight_scores)
    s_f32 = scores.astype(jnp.float32)
    cur = jnp.where(s_f32 > NEG, s_f32, NEG)
    masked = jnp.finfo(jnp.float32).min
    v = None if weight_scores is None else weight_scores.astype(jnp.float32)
    iota = jax.lax.broadcasted_iota(jnp.int32, cur.shape, 1)

    vals, idxs = [], []
    for _ in range(int(topk)):
        m = jnp.max(cur, axis=-1, keepdims=True)
        idx = jnp.min(jnp.where(cur == m, iota, n_experts - 1), axis=-1, keepdims=True)
        picked = iota == idx
        w_j = m if v is None else jnp.sum(jnp.where(picked, v, 0.0), axis=-1, keepdims=True)
        vals.append(w_j)
        idxs.append(idx)
        cur = jnp.where(picked, masked, cur)
    return jnp.concatenate(vals, axis=-1), jnp.concatenate(idxs, axis=-1).astype(jnp.int32)


def select_noaux_topk(
    scores: Any, topk: int = 8, *, weight_scores: Optional[Any] = None, use_pallas: Optional[bool] = None,
    block_rows: int = DEFAULT_BLOCK_ROWS, interpret: bool = False,
) -> Tuple[Any, Any]:
    """Dispatch split-table top-k to Pallas on TPU (or ``interpret=True``) and pure JAX on CPU."""
    jax, _, _ = _jax_mods()
    pallas_on = router_noaux_pallas_enabled() if use_pallas is None else bool(use_pallas)
    if pallas_on and (interpret or jax.default_backend() == "tpu"):
        return pallas_select_noaux(
            scores, topk=topk, block_rows=block_rows, weight_scores=weight_scores, interpret=interpret
        )
    return rowmax_select_noaux(scores, topk=topk, weight_scores=weight_scores)


def apply_scoring_fn(scoring_fn: str, logits: Any) -> Any:
    """Apply MoE router scoring activation in float32."""
    jax, jnp, _ = _jax_mods()
    x = logits.astype(jnp.float32)
    if scoring_fn == "sigmoid":
        return jax.nn.sigmoid(x)
    if scoring_fn == "softmax":
        return jax.nn.softmax(x, axis=-1)
    if scoring_fn == "sqrtsoftplus":
        sp = jnp.where(x > SOFTPLUS_THRESHOLD, x, jnp.log1p(jnp.exp(jnp.minimum(x, SOFTPLUS_THRESHOLD))))
        return jnp.sqrt(sp)
    if scoring_fn in ("none", "identity"):
        return x
    raise ValueError(f"Unsupported scoring_fn {scoring_fn!r}; accepted: {SCORE_FUNCS}")


def _apply_group_mask(selection_scores: Any, *, num_expert_group: int, topk_group: int, has_bias: bool) -> Any:
    """Mask non-winning expert groups to ``NEG`` for group-limited ``noaux_tc``."""
    jax, jnp, _ = _jax_mods()
    num_tokens, n_experts = int(selection_scores.shape[0]), int(selection_scores.shape[1])
    if n_experts % num_expert_group != 0:
        raise ValueError(f"n_experts={n_experts} not divisible by num_expert_group={num_expert_group}")
    per_group = n_experts // num_expert_group
    grouped = selection_scores.reshape(num_tokens, num_expert_group, per_group)
    if has_bias and per_group >= 2:
        top2, _ = rowmax_select_noaux(grouped.reshape(-1, per_group), topk=2)
        group_scores = top2.sum(axis=-1).reshape(num_tokens, num_expert_group)
    else:
        group_scores = jnp.max(grouped, axis=-1)
    _, winning_groups = rowmax_select_noaux(group_scores, topk=topk_group)
    group_mask = jax.nn.one_hot(winning_groups, num_expert_group, dtype=jnp.bool_).any(axis=1)
    return jnp.where(group_mask[:, :, None], grouped, NEG).reshape(num_tokens, n_experts)


def select_experts_noaux(
    gating_output: Any, topk: int, *, renormalize: bool = True, scoring_fn: str = "sigmoid",
    expert_score_correction_bias: Optional[Any] = None, num_valid_tokens: Optional[Any] = None,
    valid_token_mask: Optional[Any] = None, pad_to_expert0: bool = True, routed_scaling_factor: float = 1.0,
    norm_eps: float = 0.0, num_expert_group: int = 1, topk_group: Optional[int] = None,
    use_pallas: Optional[bool] = None, block_rows: int = DEFAULT_BLOCK_ROWS, interpret: bool = False,
    approx_topk: Optional[bool] = None, approx_recall_target: Optional[float] = None,
    nonfinite_uniform_fallback: bool = False,
) -> Tuple[Any, Any]:
    """End-to-end NoAux router: score -> split-table top-k / approx_max_k -> pad-to-expert0."""
    jax, jnp, _ = _jax_mods()
    if gating_output.ndim != 2:
        raise ValueError(f"gating_output must be 2D [tokens, experts], got {gating_output.shape}")
    num_tokens, n_experts = int(gating_output.shape[0]), int(gating_output.shape[1])
    raw_scores = apply_scoring_fn(scoring_fn, gating_output)

    has_bias = expert_score_correction_bias is not None
    if has_bias:
        bias_f32 = jnp.asarray(expert_score_correction_bias, dtype=jnp.float32).reshape(-1)
        if int(bias_f32.shape[0]) != n_experts:
            raise ValueError(f"expert_score_correction_bias {bias_f32.shape} != [{n_experts}]")
        selection_scores = raw_scores + bias_f32[None, :]
    else:
        selection_scores = raw_scores

    row_finite = jnp.all(jnp.isfinite(gating_output), axis=-1, keepdims=True) & jnp.all(
        jnp.isfinite(selection_scores), axis=-1, keepdims=True
    )
    has_group_limit = (
        int(num_expert_group) > 1 and topk_group is not None and int(topk_group) < int(num_expert_group)
    )
    if has_group_limit:
        assert topk_group is not None
        selection_scores = _apply_group_mask(
            selection_scores, num_expert_group=int(num_expert_group), topk_group=int(topk_group), has_bias=has_bias,
        )

    use_approx = approx_topk_enabled() if approx_topk is None else bool(approx_topk)
    has_split_table = has_bias or has_group_limit
    if use_approx:
        rt = approx_topk_recall_target() if approx_recall_target is None else float(approx_recall_target)
        if has_split_table:
            safe_sel = jnp.where(jnp.isfinite(selection_scores), selection_scores, NEG)
            _, topk_indices = jax.lax.approx_max_k(safe_sel, k=int(topk), recall_target=rt)
            topk_indices = topk_indices.astype(jnp.int32)
            topk_weights = jnp.take_along_axis(raw_scores, topk_indices, axis=-1)
        else:
            safe_raw = jnp.where(jnp.isfinite(raw_scores), raw_scores, NEG)
            topk_weights, topk_indices = jax.lax.approx_max_k(safe_raw, k=int(topk), recall_target=rt)
            topk_indices = topk_indices.astype(jnp.int32)
    else:
        topk_weights, topk_indices = select_noaux_topk(
            selection_scores, topk=int(topk), weight_scores=raw_scores if has_split_table else None,
            use_pallas=use_pallas, block_rows=block_rows, interpret=interpret,
        )

    if renormalize:
        denom = topk_weights.sum(axis=-1, keepdims=True) + jnp.float32(norm_eps)
        safe_denom = jnp.where(denom > 0.0, denom, jnp.float32(1.0))
        topk_weights = jnp.where(denom > 0.0, topk_weights / safe_denom, jnp.zeros_like(topk_weights))
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * jnp.float32(routed_scaling_factor)

    if nonfinite_uniform_fallback:
        uniform = jnp.full_like(topk_weights, jnp.float32(routed_scaling_factor) / jnp.float32(topk))
        topk_weights = jnp.where(row_finite, topk_weights, uniform)
    else:
        topk_weights = jnp.where(row_finite, topk_weights, jnp.zeros_like(topk_weights))
        topk_indices = jnp.where(row_finite, topk_indices, jnp.int32(0))

    if pad_to_expert0 and (num_valid_tokens is not None or valid_token_mask is not None):
        token_valid = jnp.ones((num_tokens, 1), dtype=jnp.bool_)
        if num_valid_tokens is not None:
            n_valid = jnp.asarray(num_valid_tokens, dtype=jnp.int32).reshape(())
            token_valid = token_valid & (jnp.arange(num_tokens, dtype=jnp.int32)[:, None] < n_valid)
        if valid_token_mask is not None:
            token_valid = token_valid & jnp.asarray(valid_token_mask, dtype=jnp.bool_).reshape(num_tokens, 1)
        topk_indices = jnp.where(token_valid, topk_indices, jnp.int32(0))
        topk_weights = jnp.where(token_valid, topk_weights, jnp.zeros_like(topk_weights))

    return topk_weights.astype(jnp.float32), topk_indices.astype(jnp.int32)

__all__ = [
    "DEFAULT_APPROX_RECALL_TARGET", "DEFAULT_BLOCK_ROWS", "MOE_APPROX_TOPK_ENV",
    "MOE_APPROX_TOPK_RECALL_ENV", "NEG", "SCORE_FUNCS", "SOFTPLUS_THRESHOLD",
    "TPU_ROUTER_APPROX_TOPK_ENV", "TPU_ROUTER_NOAUX_PALLAS_ENV", "apply_scoring_fn",
    "approx_topk_enabled", "approx_topk_recall_target", "configure",
    "pallas_select_noaux", "reset_config", "router_noaux_pallas_enabled", "rowmax_select_noaux",
    "select_experts_noaux", "select_noaux_topk",
]
