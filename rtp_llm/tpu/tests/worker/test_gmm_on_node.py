# SPDX-License-Identifier: Apache-2.0
"""TPU-gated GMM (megablox gmm_v2) control-plane and EP parity test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from _test_helpers import rel_l2, require_tpu, silu_mul_np
from rtp_llm.tpu.worker.quant import mxfp


@dataclass(frozen=True)
class _RoutingPlan:
    group_sizes: np.ndarray
    token_indices_sorted: np.ndarray
    revert_indices: np.ndarray
    valid_mask: np.ndarray
    num_tokens: int
    topk: int
    num_experts: int

    @property
    def routed_rows(self) -> int:
        return int(self.token_indices_sorted.shape[0])

    @property
    def expert_offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.group_sizes.astype(np.int64))])


def _plan_routing(
    topk_ids: np.ndarray, topk_weights: np.ndarray, *, num_experts: int, experts_start: Optional[int] = None
) -> _RoutingPlan:
    ids, weights = np.asarray(topk_ids), np.asarray(topk_weights)
    t_cnt, k_cnt = int(ids.shape[0]), int(ids.shape[1])
    if experts_start is not None:
        local = ids.astype(np.int64) - int(experts_start)
        in_shard = (local >= 0) & (local < num_experts)
        weights = np.where(in_shard, weights, 0.0)
        ids = np.where(in_shard, local, -1).astype(np.int32)
    ids_flat = ids.reshape(-1).astype(np.int32)
    valid = ids_flat >= 0
    sorted_idx = np.argsort(np.where(valid, ids_flat, num_experts).astype(np.int32), kind="stable").astype(np.int32)
    revert = np.empty_like(sorted_idx)
    revert[sorted_idx] = np.arange(sorted_idx.shape[0], dtype=np.int32)
    return _RoutingPlan(
        np.bincount(ids_flat[valid].astype(np.int64), minlength=num_experts).astype(np.int32),
        (sorted_idx // k_cnt).astype(np.int32),
        revert,
        valid.reshape(t_cnt, k_cnt),
        t_cnt,
        k_cnt,
        num_experts,
    )


def _synth_mxfp4(n, k, rng, group=32):
    codes = rng.integers(0, 16, size=(n, k)).astype(np.uint8)
    packed = ((codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)).astype(np.int8)
    return packed, rng.integers(120, 136, size=(n, k // group)).astype(np.uint8)


def _bcast_e(mat, n_experts):
    return np.ascontiguousarray(np.broadcast_to(mat[None], (n_experts,) + mat.shape))


def _fused_w13_ref(w1w, w1s, w3w, w3s, n_e):
    return _bcast_e(
        np.concatenate([mxfp.dequant_mxfp4_g32_host(w1w, w1s).T, mxfp.dequant_mxfp4_g32_host(w3w, w3s).T], axis=-1),
        n_e,
    )


def _w2_ref(w2w, w2s, n_e):
    return _bcast_e(mxfp.dequant_mxfp4_g32_host(w2w, w2s).T, n_e)


def _decode_packed_u8_block512(packed, scale):
    e, kh, n = packed.shape
    codes = np.empty((e, kh * 2, n), dtype=np.uint8)
    codes[:, 0::2, :] = packed & np.uint8(0x0F)
    codes[:, 1::2, :] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    return np.ascontiguousarray(
        (mxfp.E2M1_CODE_VALUES_F32[codes].reshape(e, scale.shape[1], (kh * 2) // scale.shape[1], n) * scale).reshape(
            e, kh * 2, n
        )
    )


def _numpy_moe_golden(hidden_f32, plan, topk_weights, w13_ref, w2_ref, act, limit):
    x = np.ascontiguousarray(np.asarray(hidden_f32)[plan.token_indices_sorted])
    rows, offsets = np.zeros((x.shape[0], w2_ref.shape[-1]), np.float32), plan.expert_offsets
    for g in range(plan.num_experts):
        lo, hi = int(offsets[g]), int(offsets[g + 1])
        if hi > lo:
            rows[lo:hi] = silu_mul_np(x[lo:hi] @ w13_ref[g], None if act == "silu" else limit) @ w2_ref[g]
    tok = rows[plan.revert_indices].astype(np.float32) * np.asarray(topk_weights, np.float32).reshape(-1)[:, None]
    return np.where(plan.valid_mask[..., None], tok.reshape(plan.num_tokens, plan.topk, -1), 0.0).sum(axis=1)


def _run_fused_moe_gmm(
    hidden, ids, weights, w13, w2, w13_scale, w2_scale, *, n_experts, topk, activation, experts_start=None
):
    import jax
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter

    out = gmm_moe_adapter.fused_moe_gmm(
        jnp.asarray(hidden), jnp.asarray(w13), jnp.asarray(w2), jnp.asarray(w13_scale), jnp.asarray(w2_scale),
        jnp.asarray(weights), jnp.asarray(ids), topk=topk, num_experts=int(n_experts), activation=activation,
        experts_start=None if experts_start is None else jnp.asarray(experts_start, jnp.int32),
        rhs_quant_dtype=jnp.float4_e2m1fn.dtype,
    )
    return np.asarray(jax.device_get(out))


def _assert_rel_l2(got, want, tol=1e-1):
    assert np.all(np.isfinite(got)) and rel_l2(got, want) <= tol


def test_tpu_control_plane_and_dsv41_glm53_ep_gmm_parity():
    _, jnp, _ = require_tpu(1)
    from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter

    rng = np.random.default_rng(0)
    ids = rng.integers(0, 8, size=(32, 6)).astype(np.int32)
    weights = rng.random((32, 6)).astype(np.float32)
    ids[rng.random((32, 6)) < 0.15] = -1
    plan = _plan_routing(ids, weights, num_experts=8)
    x, gs, rev, _, valid, tok_s = gmm_moe_adapter.prepare_routed_inputs(
        jnp.zeros((32, 16), jnp.float32), jnp.asarray(ids), jnp.asarray(weights), local_num_experts=8, topk=6
    )
    np.testing.assert_array_equal(np.asarray(gs), plan.group_sizes)
    np.testing.assert_array_equal(np.asarray(valid), plan.valid_mask)
    assert np.asarray(x).shape == (plan.routed_rows, 16)
    assert np.array_equal(np.asarray(tok_s)[np.asarray(rev)], np.arange(32, dtype=np.int64).repeat(6))

    inter, hidden, n_exp, num_tokens, topk = 128, 256, 4, 8, 3
    (w1w, w1s), (w3w, w3s), (w2w, w2s) = (
        _synth_mxfp4(inter, hidden, rng), _synth_mxfp4(inter, hidden, rng), _synth_mxfp4(hidden, inter, rng)
    )
    for local_e, global_e, start in ((n_exp, n_exp, None), (2, 8, 4)):
        res = mxfp.convert_expert_layer(
            np.stack([w1w] * local_e), np.stack([w1s] * local_e),
            np.stack([w3w] * local_e), np.stack([w3s] * local_e),
            np.stack([w2w] * local_e), np.stack([w2s] * local_e),
            n_experts=local_e, inter=inter, hidden=hidden, fuse_gate_up=True,
        )
        e_ids = rng.integers(0, global_e, size=(num_tokens, topk)).astype(np.int32)
        e_w = rng.random((num_tokens, topk)).astype(np.float32)
        h_f = rng.random((num_tokens, hidden)).astype(np.float32)
        _assert_rel_l2(
            _run_fused_moe_gmm(
                h_f, e_ids, e_w, res.w13_packed, res.w2_packed, res.w13_scale_f32, res.w2_scale_f32,
                n_experts=local_e, topk=topk, activation="silu_and_mul_with_clamp", experts_start=start,
            ),
            _numpy_moe_golden(
                h_f, _plan_routing(e_ids, e_w, num_experts=local_e, experts_start=start), e_w,
                _fused_w13_ref(w1w, w1s, w3w, w3s, local_e), _w2_ref(w2w, w2s, local_e),
                "silu_and_mul_with_clamp", 10.0,
            ),
        )

    (w13w, w13s), (w2w_g, w2s_g) = _synth_mxfp4(1024, 512, rng), _synth_mxfp4(512, 512, rng)
    w13_p, w13_sc = mxfp.requant_mxfp4_g32_to_block512(np.stack([w13w] * 2), np.stack([w13s] * 2), pack=True)
    w2_p, w2_sc = mxfp.requant_mxfp4_g32_to_block512(np.stack([w2w_g] * 2), np.stack([w2s_g] * 2), pack=True)
    g_ids = rng.integers(0, 2, size=(8, 2)).astype(np.int32)
    g_w = rng.random((8, 2)).astype(np.float32)
    g_h = rng.random((8, 512)).astype(np.float32)
    _assert_rel_l2(
        _run_fused_moe_gmm(g_h, g_ids, g_w, w13_p, w2_p, w13_sc, w2_sc, n_experts=2, topk=2, activation="silu"),
        _numpy_moe_golden(
            g_h, _plan_routing(g_ids, g_w, num_experts=2), g_w,
            _decode_packed_u8_block512(w13_p, w13_sc), _decode_packed_u8_block512(w2_p, w2_sc), "silu", None,
        ),
    )
