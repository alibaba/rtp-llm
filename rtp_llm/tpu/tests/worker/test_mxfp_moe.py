# -*- coding: utf-8 -*-
"""CPU-JAX unit & 8-device EP/W4A8 parity test for mxfp_moe kernels."""

from __future__ import annotations

import ast
import inspect
import tracemalloc
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import patch

import numpy as np

from _test_helpers import rel_l2, require_jax, run_py_snippet, silu_mul_np
from rtp_llm.tpu.worker.runtime import spmd_mesh as spmd


def _np_moe_act(gate_up: np.ndarray, activation: str) -> np.ndarray:
    act = activation.strip().lower()
    clamp = (
        float(act.split(":", 1)[1]) if ":" in act else 10.0
    ) if act.startswith("silu_and_mul_with_clamp") else None
    return silu_mul_np(gate_up, clamp)


def _ref_ffn_f32(
    jnp: Any,
    x_bf16: Any,
    w_gu_bf16: Any,
    w_d_bf16: Any,
    act: str,
    *,
    is_3d: bool,
    group_sizes: Optional[Any] = None,
) -> np.ndarray:
    xf, wg, wd = (np.asarray(a.astype(jnp.float32), dtype=np.float32) for a in (x_bf16, w_gu_bf16, w_d_bf16))
    if is_3d:
        return np.stack([_np_moe_act(xf[e] @ wg[e].T, act) @ wd[e].T for e in range(wg.shape[0])], axis=0)
    out, pos = np.zeros((xf.shape[0], wd.shape[1]), dtype=np.float32), 0
    for g, cnt in enumerate(np.asarray(group_sizes, dtype=np.int64).tolist()):
        if cnt > 0:
            out[pos : pos + cnt] = _np_moe_act(xf[pos : pos + cnt] @ wg[g].T, act) @ wd[g].T
            pos += cnt
    return out


def test_mxfp_moe_quant_gmm_smem_and_ep_w4a8_parity() -> None:
    """Verify lazy import, MXFP8/4 quantization, representative GMM shapes, 8-dev EP, and 4-dev W4A8 SPMD."""
    run_py_snippet(
        "import sys, rtp_llm.tpu.worker.kernels.mxfp_moe as m\n"
        "assert 'jax' not in sys.modules and 'torch' not in sys.modules and m.MXFP_GROUP_SIZE == 32\n"
    )
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.mxfp_moe import (
        ep_moe_w4a8_decode,
        ep_moe_w4a8_prefill,
        prepare_w4a8_expert_weights,
    )
    from rtp_llm.tpu.worker.kernels.mxfp_moe.ep_dispatch import (
        compute_topk_routing,
        ici_bytes_saved_report,
        mxfp_ep_moe_forward,
    )
    from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import (
        apply_moe_activation,
        mxfp_moe_ffn,
        probe_tpu_mxfp_capabilities,
    )
    from rtp_llm.tpu.worker.kernels.mxfp_moe.quantize import (
        codes_to_e2m1_values,
        dequant_mxfp4_g32,
        dequant_mxfp8_g32,
        e8m0_to_fp32,
        ingest_ocp_mxfp4_g32,
        quantize_mxfp8_g32,
        quantize_weight_mxfp4_g32,
    )

    # 1. Quantization, E8M0, OCP ingest, and memory-bounded chunked weight quantization
    rng = np.random.default_rng(42)
    x_np = (rng.standard_normal((16, 256)) * rng.uniform(0.05, 8.0, (16, 1))).astype(np.float32)
    x_np[0, :32] = 0.0
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    xq, xs = quantize_mxfp8_g32(x)
    recon = np.asarray(dequant_mxfp8_g32(xq, xs, out_dtype=jnp.float32))
    assert xq.dtype == jnp.float8_e4m3fn and tuple(xs.shape) == (16, 8)
    assert rel_l2(recon, np.asarray(x.astype(jnp.float32))) < 0.035 and np.all(recon[0, :32] == 0.0)
    np.testing.assert_allclose(
        np.asarray(e8m0_to_fp32(jnp.asarray([0, 1, 126, 127, 128, 254], jnp.uint8)), np.float32),
        np.array([2.0**-127, 2.0**-126, 0.5, 1.0, 2.0, 2.0**127], np.float32),
        rtol=0.0,
        atol=0.0,
    )

    w_np = np.random.default_rng(7).standard_normal((37, 64, 128)).astype(np.float32)
    tracemalloc.start()
    wq, ws = quantize_weight_mxfp4_g32(w_np, expert_chunk_size=8)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 512 * 1024 * 1024 and tuple(ws.shape) == (37, 64, 4)
    assert rel_l2(np.asarray(dequant_mxfp4_g32(wq, ws, out_dtype=jnp.float32)), w_np) < 0.20

    low = rng.integers(0, 16, size=(10, 32, 32), dtype=np.uint8)
    high = rng.integers(0, 16, size=(10, 32, 32), dtype=np.uint8)
    scale_u8 = rng.integers(110, 140, size=(10, 32, 2), dtype=np.uint8)
    ref_ocp = (
        np.asarray(codes_to_e2m1_values(jnp.asarray(np.stack([low, high], axis=-1).reshape(10, 32, 64)))).reshape(
            10, 32, 2, 32
        )
        * np.asarray(e8m0_to_fp32(jnp.asarray(scale_u8)))[..., None]
    ).reshape(10, 32, 64)
    iwq, iws = ingest_ocp_mxfp4_g32((low | (high << 4)).astype(np.uint8).view(np.int8), scale_u8, expert_chunk_size=4)
    np.testing.assert_allclose(np.asarray(dequant_mxfp4_g32(iwq, iws, out_dtype=jnp.float32)), ref_ocp, rtol=0.0, atol=0.0)

    # 2. Representative model FFN modes (SiLU and clamped SiLU)
    for h_dim, i_dim, act in ((320, 128, "silu"), (320, 128, "silu_and_mul_with_clamp:10.0")):
        e_loc = 4
        w_gu = jnp.asarray((rng.standard_normal((e_loc, 2 * i_dim, h_dim)) * 0.25).astype(np.float32), dtype=jnp.bfloat16)
        w_d = jnp.asarray((rng.standard_normal((e_loc, h_dim, i_dim)) * 0.25).astype(np.float32), dtype=jnp.bfloat16)
        w_gu_q, w_gu_s = quantize_weight_mxfp4_g32(w_gu, expert_chunk_size=2)
        w_d_q, w_d_s = quantize_weight_mxfp4_g32(w_d, expert_chunk_size=2)
        x_3d = jnp.asarray(rng.standard_normal((e_loc, 6, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
        xq_3d, xs_3d = quantize_mxfp8_g32(x_3d)
        y_3d = mxfp_moe_ffn(xq_3d, xs_3d, w_gu_q, w_gu_s, w_d_q, w_d_s, activation=act, mode="scaled_matmul")
        assert rel_l2(np.asarray(y_3d, np.float32), _ref_ffn_f32(jnp, x_3d, w_gu, w_d, act, is_3d=True)) < 0.28
        gs = jnp.asarray([5, 0, 7, 4], dtype=jnp.int32)
        x_2d = jnp.asarray(rng.standard_normal((16, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
        xq_2d, xs_2d = quantize_mxfp8_g32(x_2d)
        ref_2d = _ref_ffn_f32(jnp, x_2d, w_gu, w_d, act, is_3d=False, group_sizes=gs)
        for mode_2d in ("pallas_gmm", "tokamax_fused", "tokamax_b256_fused"):
            y_2d = mxfp_moe_ffn(xq_2d, xs_2d, w_gu_q, w_gu_s, w_d_q, w_d_s, gs, activation=act, mode=mode_2d)
            assert rel_l2(np.asarray(y_2d, np.float32), ref_2d) < 0.28

    # 3. Routing report, capability probe, 8-dev EP dispatch, and 4-dev W4A8 SPMD prefill/decode parity
    assert abs(ici_bytes_saved_report(4096, 6144)["reduction_pct"] - 48.4375) < 1e-4
    info = probe_tpu_mxfp_capabilities()
    if jax.default_backend() == "tpu":
        assert info["has_e4m3fn"] and info["has_e8m0fnu"] and info["has_e2m1fn"]

    mesh8 = Mesh(np.array(devs[:8]), axis_names=("ep",))
    t_glob, h_ep, i_ep, e_tot, topk, act_str = 16, 64, 64, 16, 4, "silu_and_mul_with_clamp:10.0"
    x_ep = jnp.asarray(rng.standard_normal((t_glob, h_ep)).astype(np.float32), dtype=jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((t_glob, e_tot)).astype(np.float32))
    bias = jnp.asarray((rng.standard_normal((e_tot,)) * 0.5).astype(np.float32))
    w_gu_ep = jnp.asarray((rng.standard_normal((e_tot, 2 * i_ep, h_ep)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w_d_ep = jnp.asarray((rng.standard_normal((e_tot, h_ep, i_ep)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w_gu_q, w_gu_s = quantize_weight_mxfp4_g32(w_gu_ep, expert_chunk_size=4)
    w_d_q, w_d_s = quantize_weight_mxfp4_g32(w_d_ep, expert_chunk_size=4)
    ids, wts = compute_topk_routing(logits, topk, scoring_func="sqrtsoftplus", router_bias=bias, routed_scaling=1.5, norm_topk_prob=True)
    ref_ep = np.zeros((t_glob, h_ep), np.float32)
    xf, wg_f, wd_f, ids_np, wts_np = (
        np.asarray(x_ep, np.float32), np.asarray(w_gu_ep, np.float32), np.asarray(w_d_ep, np.float32), np.asarray(ids), np.asarray(wts)
    )
    for t in range(t_glob):
        for k in range(topk):
            eid = int(ids_np[t, k])
            ref_ep[t] += wts_np[t, k] * (
                np.asarray(apply_moe_activation(jnp.asarray(xf[t : t + 1] @ wg_f[eid].T), activation=act_str))[0] @ wd_f[eid].T
            )
    for d_mode, g_mode in (("allgather", "scaled_matmul"), ("ragged_a2a", "pallas_gmm"), ("ragged_a2a", "tokamax_fused")):
        y = mxfp_ep_moe_forward(
            x_ep, logits, w_gu_q, w_gu_s, w_d_q, w_d_s, mesh=mesh8, ep_axis_name="ep", topk=topk,
            scoring_func="sqrtsoftplus", router_bias=bias, routed_scaling=1.5, activation=act_str,
            dispatch_mode=d_mode, gemm_mode=g_mode,
        )
        assert rel_l2(np.asarray(y, dtype=np.float32), ref_ep) < 0.28

    mesh4 = Mesh(np.array(devs[:4]), ("ep",))
    e4, h4, i4, t4, k4 = 8, 256, 256, 8, 2
    w13 = jnp.asarray(rng.normal(0, 0.25, (e4, h4, i4 * 2)).astype(np.float32), jnp.bfloat16)
    w2 = jnp.asarray(rng.normal(0, 0.25, (e4, i4, h4)).astype(np.float32), jnp.bfloat16)
    sh_e, sh_x = NamedSharding(mesh4, P("ep")), NamedSharding(mesh4, P("ep", None))
    x4 = jnp.asarray(rng.normal(0, 0.5, (t4, h4)).astype(np.float32), jnp.bfloat16)
    logits4 = rng.normal(0, 1.0, (t4, e4)).astype(np.float32)
    ids4 = np.argsort(-logits4, axis=-1)[:, :k4].astype(np.int32)
    raw_w4 = np.exp(np.take_along_axis(logits4, ids4, axis=-1))
    wts4 = jnp.asarray((raw_w4 / raw_w4.sum(axis=-1, keepdims=True)).astype(np.float32), jnp.bfloat16)
    ref4 = np.zeros((t4, h4), dtype=np.float32)
    x4_np, wts4_np, w13_np, w2_np = (
        np.asarray(x4, np.float32), np.asarray(wts4, np.float32), np.asarray(w13, np.float32), np.asarray(w2, np.float32)
    )
    for t in range(t4):
        for ki in range(k4):
            eid = int(ids4[t, ki])
            g1, u1 = x4_np[t] @ w13_np[eid, :, :i4], x4_np[t] @ w13_np[eid, :, i4:]
            ref4[t] += wts4_np[t, ki] * (((g1 / (1.0 + np.exp(-g1))) * u1) @ w2_np[eid])

    specs = (P("ep", None), P("ep", None), P("ep", None), P("ep"), P("ep"), P("ep"), P("ep"))
    for lay in ("kn", "nk"):
        qw13, qs13 = prepare_w4a8_expert_weights(w13, cpu_pack_layout=lay)
        qw2, qs2 = prepare_w4a8_expert_weights(w2, cpu_pack_layout=lay)
        pf = spmd.shard_map_compat(
            jax,
            lambda hx, tw, ti, ew13, es13, ew2, es2: ep_moe_w4a8_prefill(
                hx, tw, ti, ew13, es13, ew2, es2, ep_axis="ep", ep_size=4, min_cap=8
            ),
            mesh=mesh4,
            in_specs=specs,
            out_specs=P("ep", None),
        )
        dc = spmd.shard_map_compat(
            jax,
            lambda hx, tw, ti, ew13, es13, ew2, es2: ep_moe_w4a8_decode(
                hx, tw, ti, ew13, es13, ew2, es2, ep_axis="ep", ep_size=4
            ),
            mesh=mesh4,
            in_specs=specs,
            out_specs=P("ep", None),
        )
        args = (
            jax.device_put(x4, sh_x), jax.device_put(wts4, sh_x), jax.device_put(jnp.asarray(ids4, jnp.int32), sh_x),
            jax.device_put(qw13, sh_e), jax.device_put(qs13, sh_e), jax.device_put(qw2, sh_e), jax.device_put(qs2, sh_e),
        )
        assert rel_l2(np.asarray(pf(*args), np.float32), ref4) < 0.25
        assert rel_l2(np.asarray(dc(*args), np.float32), ref4) < 0.25


def _cpu_ragged_all_to_all_fn(jnp: Any, lax: Any) -> Any:
    """Pure-JAX ``all_gather`` simulator for ``jax.lax.ragged_all_to_all`` on CPU."""

    def _impl(
        operand: Any,
        output: Any,
        input_offsets: Any,
        send_sizes: Any,
        output_offsets: Any,
        recv_sizes: Any,
        *,
        axis_name: str,
    ) -> Any:
        me = lax.axis_index(axis_name)
        all_op = lax.all_gather(operand, axis_name, axis=0)
        all_in = lax.all_gather(input_offsets, axis_name, axis=0)
        all_sz = lax.all_gather(send_sizes, axis_name, axis=0)
        all_out = lax.all_gather(output_offsets, axis_name, axis=0)
        recv_ok = jnp.all(all_sz[:, me] == recv_sizes)
        max_send, out_cap = int(operand.shape[0]), int(output.shape[0])
        k = jnp.arange(max_send, dtype=jnp.int32)
        out = output
        for src in range(int(all_op.shape[0])):
            cnt = jnp.where(recv_ok, jnp.minimum(all_sz[src, me], recv_sizes[src]), jnp.int32(0))
            src_off, dst_off = all_in[src, me], all_out[src, me]
            valid = k < cnt
            src_idx = jnp.clip(src_off + k, 0, max(0, max_send - 1))
            dst_idx = jnp.where(valid, dst_off + k, out_cap)
            out = out.at[dst_idx].set(all_op[src, src_idx], mode="drop")
        return out

    return _impl


def test_ep_moe_has_ragged_a2a_and_mxfp_tpu_dispatch_branches() -> None:
    """Verify ``ep_moe._has_ragged_a2a`` contract and TPU-mocked ragged_a2a vs fallback paths."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.mxfp_moe import ep_dispatch as mxfp_ep_mod
    from rtp_llm.tpu.worker.kernels.mxfp_moe.ep_dispatch import compute_topk_routing, mxfp_ep_moe_forward
    from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation
    from rtp_llm.tpu.worker.kernels.mxfp_moe.quantize import quantize_weight_mxfp4_g32
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    assert ep_moe._has_ragged_a2a(None) is False
    assert ep_moe._has_ragged_a2a(SimpleNamespace()) is False
    assert ep_moe._has_ragged_a2a(SimpleNamespace(lax=SimpleNamespace())) is False
    assert ep_moe._has_ragged_a2a(SimpleNamespace(lax=SimpleNamespace(ragged_all_to_all=None))) is False
    assert ep_moe._has_ragged_a2a(SimpleNamespace(lax=SimpleNamespace(ragged_all_to_all=lambda *a, **k: None))) is True
    assert ep_moe._has_ragged_a2a(jax) is ("ragged_all_to_all" in dir(jax.lax) and jax.lax.ragged_all_to_all is not None)

    rng = np.random.default_rng(20261202)
    mesh8 = Mesh(np.array(devs[:8]), axis_names=("ep",))
    t_glob, h_ep, i_ep, e_tot, topk, act_str = 16, 64, 64, 16, 4, "silu_and_mul_with_clamp:10.0"
    x_ep = jnp.asarray(rng.standard_normal((t_glob, h_ep)).astype(np.float32), dtype=jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((t_glob, e_tot)).astype(np.float32))
    bias = jnp.asarray((rng.standard_normal((e_tot,)) * 0.5).astype(np.float32))
    w_gu_ep = jnp.asarray((rng.standard_normal((e_tot, 2 * i_ep, h_ep)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w_d_ep = jnp.asarray((rng.standard_normal((e_tot, h_ep, i_ep)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w_gu_q, w_gu_s = quantize_weight_mxfp4_g32(w_gu_ep, expert_chunk_size=4)
    w_d_q, w_d_s = quantize_weight_mxfp4_g32(w_d_ep, expert_chunk_size=4)
    ids, wts = compute_topk_routing(
        logits, topk, scoring_func="sqrtsoftplus", router_bias=bias, routed_scaling=1.5, norm_topk_prob=True
    )
    ref_ep = np.zeros((t_glob, h_ep), np.float32)
    xf, wg_f, wd_f, ids_np, wts_np = (
        np.asarray(x_ep, np.float32),
        np.asarray(w_gu_ep, np.float32),
        np.asarray(w_d_ep, np.float32),
        np.asarray(ids),
        np.asarray(wts),
    )
    for t in range(t_glob):
        for k in range(topk):
            eid = int(ids_np[t, k])
            ref_ep[t] += wts_np[t, k] * (
                np.asarray(apply_moe_activation(jnp.asarray(xf[t : t + 1] @ wg_f[eid].T), activation=act_str))[0]
                @ wd_f[eid].T
            )

    real_backend = str(jax.default_backend())
    orig_backend_fn = jax.default_backend
    orig_ag = mxfp_ep_mod.ep_dispatch_mxfp8_allgather
    orig_ffn = mxfp_ep_mod.mxfp_moe_ffn

    ag_calls: list[bool] = []

    def _spy_ag(*args: Any, **kwargs: Any) -> Any:
        ag_calls.append(True)
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_ag(*args, **kwargs)

    def _wrap_ffn(*args: Any, **kwargs: Any) -> Any:
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_ffn(*args, **kwargs)

    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", None, create=True),
        patch.object(mxfp_ep_mod, "ep_dispatch_mxfp8_allgather", _spy_ag),
    ):
        y_fallback = mxfp_ep_moe_forward(
            x_ep, logits, w_gu_q, w_gu_s, w_d_q, w_d_s, mesh=mesh8, ep_axis_name="ep", topk=topk,
            scoring_func="sqrtsoftplus", router_bias=bias, routed_scaling=1.5, activation=act_str,
            dispatch_mode="ragged_a2a", gemm_mode="pallas_gmm",
        )
    assert ag_calls == [True]
    assert rel_l2(np.asarray(y_fallback, dtype=np.float32), ref_ep) < 0.28

    ag_calls.clear()
    r2a_calls: list[int] = []
    r2a_impl = jax.lax.ragged_all_to_all if real_backend == "tpu" else _cpu_ragged_all_to_all_fn(jnp, jax.lax)

    def _spy_r2a(*args: Any, **kwargs: Any) -> Any:
        r2a_calls.append(1)
        return r2a_impl(*args, **kwargs)

    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", _spy_r2a, create=True),
        patch.object(mxfp_ep_mod, "ep_dispatch_mxfp8_allgather", _spy_ag),
        patch.object(mxfp_ep_mod, "mxfp_moe_ffn", _wrap_ffn),
    ):
        y_r2a = mxfp_ep_moe_forward(
            x_ep, logits, w_gu_q, w_gu_s, w_d_q, w_d_s, mesh=mesh8, ep_axis_name="ep", topk=topk,
            scoring_func="sqrtsoftplus", router_bias=bias, routed_scaling=1.5, activation=act_str,
            dispatch_mode="ragged_a2a", gemm_mode="pallas_gmm",
        )
    assert ag_calls == []
    assert len(r2a_calls) == 4
    assert rel_l2(np.asarray(y_r2a, dtype=np.float32), ref_ep) < 0.28

    # t_loc=0 empty-token guard under both allgather and ragged_a2a paths
    x_empty = jnp.zeros((0, h_ep), dtype=jnp.bfloat16)
    logits_empty = jnp.zeros((0, e_tot), dtype=jnp.float32)
    for d_mode in ("allgather", "ragged_a2a"):
        y_empty = mxfp_ep_moe_forward(
            x_empty, logits_empty, w_gu_q, w_gu_s, w_d_q, w_d_s, mesh=mesh8, ep_axis_name="ep", topk=topk,
            dispatch_mode=d_mode, gemm_mode="pallas_gmm",
        )
        assert y_empty.shape == (0, h_ep) and y_empty.dtype == jnp.bfloat16

    if real_backend != "tpu":
        mesh2 = Mesh(np.array(devs[:2]), axis_names=("ep",))
        sim_r2a = _cpu_ragged_all_to_all_fn(jnp, jax.lax)

        def _bad_recv_probe(op: Any) -> Any:
            return sim_r2a(
                op,
                jnp.zeros((4, 4), dtype=jnp.float32),
                jnp.zeros((2,), dtype=jnp.int32),
                jnp.array([1, 1], dtype=jnp.int32),
                jnp.zeros((2,), dtype=jnp.int32),
                jnp.array([999, 999], dtype=jnp.int32),
                axis_name="ep",
            )

        bad_out = spmd.shard_map_compat(
            jax,
            _bad_recv_probe,
            mesh=mesh2,
            in_specs=P("ep", None),
            out_specs=P("ep", None),
        )(jnp.ones((4, 4), dtype=jnp.float32))
        assert float(jnp.max(jnp.abs(bad_out))) == 0.0


def test_ep_moe_prefill_ragged_and_w4a8_dispatch_tpu_branches() -> None:
    """Verify ``ep_moe.fp8_ep_moe_prefill_ragged`` and ``w4a8_ep_moe_prefill_dispatch`` (ep=1 & TPU ep=2)."""
    jax, jnp, devs = require_jax(2)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    from rtp_llm.tpu.worker.kernels import mxfp_moe as mxfp_moe_pkg
    from rtp_llm.tpu.worker.kernels.mxfp_moe import ep_dispatch as mxfp_ep_mod
    from rtp_llm.tpu.worker.kernels.mxfp_moe import prepare_w4a8_expert_weights
    from rtp_llm.tpu.worker.kernels.mxfp_moe.quantize import dequant_mxfp4_g32, has_native_fp4, quantize_weight_mxfp4_g32
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    rng = np.random.default_rng(20261204)
    e_tot, h_dim, i_dim, t_glob, topk = 4, 256, 128, 8, 2
    w13_bf = jnp.asarray((rng.standard_normal((e_tot, h_dim, 2 * i_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w2_bf = jnp.asarray((rng.standard_normal((e_tot, i_dim, h_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)

    def _quant_fp8_e_k_n(w_bf: Any) -> Tuple[Any, Any]:
        wf = w_bf.astype(jnp.float32)
        sc = (jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), 1e-12) / 448.0).astype(jnp.bfloat16)
        wq = jnp.clip(wf / sc.astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
        return wq, sc[:, :, None, :]

    w13_f8, s13_f8 = _quant_fp8_e_k_n(w13_bf)
    w2_f8, s2_f8 = _quant_fp8_e_k_n(w2_bf)
    qw13, qs13 = prepare_w4a8_expert_weights(w13_bf, cpu_pack_layout="kn")
    qw2, qs2 = prepare_w4a8_expert_weights(w2_bf, cpu_pack_layout="kn")

    x_bf = jnp.asarray(rng.standard_normal((t_glob, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
    logits = rng.standard_normal((t_glob, e_tot)).astype(np.float32)
    top_ids = np.argsort(-logits, axis=-1)[:, :topk].astype(np.int32)
    raw_w = np.exp(np.take_along_axis(logits, top_ids, axis=-1))
    top_w = jnp.asarray((raw_w / raw_w.sum(axis=-1, keepdims=True)).astype(np.float32), dtype=jnp.bfloat16)

    def _ref_np(x_arr: Any, ti_arr: np.ndarray, tw_arr: np.ndarray, w13_n: np.ndarray, w2_n: np.ndarray) -> np.ndarray:
        xn = np.asarray(x_arr, dtype=np.float32)
        out = np.zeros_like(xn)
        for t_i in range(xn.shape[0]):
            for k_i in range(topk):
                eid = int(ti_arr[t_i, k_i])
                gu = xn[t_i] @ w13_n[eid]
                g_p, u_p = gu[:i_dim], gu[i_dim:]
                out[t_i] += tw_arr[t_i, k_i] * (((g_p / (1.0 + np.exp(-g_p))) * u_p) @ w2_n[eid])
        return out

    ref_full = _ref_np(x_bf, top_ids, np.asarray(top_w, dtype=np.float32), np.asarray(w13_bf, dtype=np.float32), np.asarray(w2_bf, dtype=np.float32))
    ti_j = jnp.asarray(top_ids, dtype=jnp.int32)

    # 1. ep_size=1, ep_axis="" (no shard_map, both native and mocked float4_e2m1fn states)
    y_ep1_fp8 = ep_moe.fp8_ep_moe_prefill_ragged(jnp, jax.lax, x_bf, top_w, ti_j, w13_f8, w2_f8, s13_f8, s2_f8, ep_axis="", ep_size=1)
    y_ep1_w4 = ep_moe.w4a8_ep_moe_prefill_dispatch(x_bf, top_w, ti_j, qw13, qs13, qw2, qs2, ep_axis="", ep_size=1)
    assert rel_l2(np.asarray(y_ep1_fp8, dtype=np.float32), ref_full) < 0.25
    assert rel_l2(np.asarray(y_ep1_w4, dtype=np.float32), ref_full) < 0.25
    with patch.object(jnp, "float4_e2m1fn", object(), create=True):
        y_ep1_m = ep_moe.w4a8_ep_moe_prefill_dispatch(x_bf, top_w, ti_j, qw13, qs13, qw2, qs2, ep_axis="", ep_size=1)
        assert rel_l2(np.asarray(y_ep1_m, dtype=np.float32), ref_full) < 0.25
    y_ep1_fp8_0 = ep_moe.fp8_ep_moe_prefill_ragged(jnp, jax.lax, x_bf[:0], top_w[:0], ti_j[:0], w13_f8, w2_f8, s13_f8, s2_f8, ep_axis="", ep_size=1)
    y_ep1_w4_0 = ep_moe.w4a8_ep_moe_prefill_dispatch(x_bf[:0], top_w[:0], ti_j[:0], qw13, qs13, qw2, qs2, ep_axis="", ep_size=1)
    y_ep1_sc_0 = ep_moe.ep_moe_w4a8_decode_sc(x_bf[:0], top_w[:0], ti_j[:0], w13_f8, s13_f8, w2_f8, s2_f8, ep_axis="", ep_size=1, jax=jax, jnp=jnp, lax=jax.lax)
    assert y_ep1_fp8_0.shape == (0, h_dim) and y_ep1_fp8_0.dtype == jnp.float32
    assert y_ep1_w4_0.shape == (0, h_dim) and y_ep1_w4_0.dtype == jnp.bfloat16
    assert y_ep1_sc_0.shape == (0, h_dim) and y_ep1_sc_0.dtype == jnp.bfloat16

    # 2. TPU-mocked ep_size=2 for fp8_ep_moe_prefill_ragged (fallback vs ragged_a2a)
    mesh2 = Mesh(np.array(devs[:2]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh2, P("ep", None)), NamedSharding(mesh2, P("ep"))
    specs = (P("ep", None), P("ep", None), P("ep", None), P("ep"), P("ep"), P("ep"), P("ep"))
    real_backend = str(jax.default_backend())
    orig_backend_fn = jax.default_backend
    r2a_impl = jax.lax.ragged_all_to_all if real_backend == "tpu" else _cpu_ragged_all_to_all_fn(jnp, jax.lax)

    orig_w4_disp = ep_moe.w4a8_ep_moe_prefill_dispatch
    orig_tokamax = tokamax_adapter.tokamax_gmm_call
    disp_calls: list[int] = []
    r2a_calls: list[int] = []

    def _spy_w4_disp(*a: Any, **k: Any) -> Any:
        disp_calls.append(1)
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_w4_disp(*a, **k)

    def _wrap_tokamax(*a: Any, **k: Any) -> Any:
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_tokamax(*a, **k)

    def _spy_r2a(*a: Any, **k: Any) -> Any:
        r2a_calls.append(1)
        return r2a_impl(*a, **k)

    fp8_args = (
        jax.device_put(x_bf, sh_x), jax.device_put(top_w, sh_x), jax.device_put(ti_j, sh_x),
        jax.device_put(w13_f8, sh_e), jax.device_put(s13_f8, sh_e), jax.device_put(w2_f8, sh_e), jax.device_put(s2_f8, sh_e),
    )
    fn_fp8 = spmd.shard_map_compat(
        jax,
        lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.fp8_ep_moe_prefill_ragged(
            jnp, jax.lax, hx, tw, ti, w1, w2_, sc1, sc2, ep_axis="ep", ep_size=2
        ),
        mesh=mesh2, in_specs=specs, out_specs=P("ep", None),
    )
    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", None, create=True),
        patch.object(ep_moe, "w4a8_ep_moe_prefill_dispatch", _spy_w4_disp),
    ):
        y_fp8_fb = fn_fp8(*fp8_args)
    assert disp_calls == [1]
    assert rel_l2(np.asarray(y_fp8_fb, dtype=np.float32), ref_full) < 0.25

    disp_calls.clear()
    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", _spy_r2a, create=True),
        patch.object(ep_moe, "w4a8_ep_moe_prefill_dispatch", _spy_w4_disp),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _wrap_tokamax),
    ):
        y_fp8_r2a = fn_fp8(*fp8_args)
    assert disp_calls == [] and len(r2a_calls) == 2
    assert rel_l2(np.asarray(y_fp8_r2a, dtype=np.float32), ref_full) < 0.25

    # 3. TPU-mocked ep_size=2 for w4a8_ep_moe_prefill_dispatch (fallback vs ep_dispatch_mxfp8_ragged_a2a)
    fn_w4 = spmd.shard_map_compat(
        jax,
        lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.w4a8_ep_moe_prefill_dispatch(
            hx, tw, ti, w1, sc1, w2_, sc2, ep_axis="ep", ep_size=2
        ),
        mesh=mesh2, in_specs=specs, out_specs=P("ep", None),
    )
    orig_w4_prefill = mxfp_moe_pkg.ep_moe_w4a8_prefill
    orig_r2a_disp = mxfp_ep_mod.ep_dispatch_mxfp8_ragged_a2a
    orig_mxfp_ffn = mxfp_ep_mod.mxfp_moe_ffn
    w4_prefill_calls: list[int] = []
    r2a_disp_calls: list[int] = []

    def _spy_w4_prefill(*a: Any, **k: Any) -> Any:
        w4_prefill_calls.append(1)
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_w4_prefill(*a, **k)

    def _spy_r2a_disp(*a: Any, **k: Any) -> Any:
        r2a_disp_calls.append(1)
        return orig_r2a_disp(*a, **k)

    def _wrap_mxfp_ffn(*a: Any, **k: Any) -> Any:
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_mxfp_ffn(*a, **k)

    if real_backend == "tpu":
        w13_f4_kn, s13_f4_kn = qw13, qs13
        w2_f4_kn, s2_f4_kn = qw2, qs2
        f4_patch_ctx = patch.object(jnp, "float4_e2m1fn", jnp.float4_e2m1fn, create=True)
    else:
        qw_args = (
            jax.device_put(x_bf, sh_x), jax.device_put(top_w, sh_x), jax.device_put(ti_j, sh_x),
            jax.device_put(qw13, sh_e), jax.device_put(qs13, sh_e), jax.device_put(qw2, sh_e), jax.device_put(qs2, sh_e),
        )
        with (
            patch.object(jax, "default_backend", lambda: "tpu"),
            patch.object(jax.lax, "ragged_all_to_all", None, create=True),
            patch.object(mxfp_moe_pkg, "ep_moe_w4a8_prefill", _spy_w4_prefill),
            patch.object(mxfp_ep_mod, "ep_dispatch_mxfp8_ragged_a2a", _spy_r2a_disp),
        ):
            y_qw_fb = fn_w4(*qw_args)
        assert r2a_disp_calls == [] and w4_prefill_calls == [1]
        assert rel_l2(np.asarray(y_qw_fb, dtype=np.float32), ref_full) < 0.25
        w4_prefill_calls.clear()

        if has_native_fp4(jnp):
            w13_f4_kn, s13_f4_kn = quantize_weight_mxfp4_g32(
                jnp.swapaxes(w13_bf, 1, 2), expert_chunk_size=2, transpose_kn=True
            )
            w2_f4_kn, s2_f4_kn = quantize_weight_mxfp4_g32(
                jnp.swapaxes(w2_bf, 1, 2), expert_chunk_size=2, transpose_kn=True
            )
            f4_patch_ctx = patch.object(jnp, "float4_e2m1fn", jnp.float4_e2m1fn, create=True)
        else:
            wq13_nk, ws13_nk = quantize_weight_mxfp4_g32(jnp.swapaxes(w13_bf, 1, 2), expert_chunk_size=2)
            wq2_nk, ws2_nk = quantize_weight_mxfp4_g32(jnp.swapaxes(w2_bf, 1, 2), expert_chunk_size=2)
            w13_f4_kn = jnp.swapaxes(
                dequant_mxfp4_g32(wq13_nk, np.full(ws13_nk.shape, 127, np.uint8), out_dtype=jnp.bfloat16), 1, 2
            )
            w2_f4_kn = jnp.swapaxes(
                dequant_mxfp4_g32(wq2_nk, np.full(ws2_nk.shape, 127, np.uint8), out_dtype=jnp.bfloat16), 1, 2
            )
            s13_f4_kn, s2_f4_kn = jnp.swapaxes(ws13_nk, 1, 2), jnp.swapaxes(ws2_nk, 1, 2)
            f4_patch_ctx = patch.object(jnp, "float4_e2m1fn", jnp.bfloat16, create=True)

    w4_f4_args = (
        jax.device_put(x_bf, sh_x), jax.device_put(top_w, sh_x), jax.device_put(ti_j, sh_x),
        jax.device_put(w13_f4_kn, sh_e), jax.device_put(s13_f4_kn, sh_e),
        jax.device_put(w2_f4_kn, sh_e), jax.device_put(s2_f4_kn, sh_e),
    )
    with (
        f4_patch_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", None, create=True),
        patch.object(mxfp_moe_pkg, "ep_moe_w4a8_prefill", _spy_w4_prefill),
        patch.object(mxfp_ep_mod, "ep_dispatch_mxfp8_ragged_a2a", _spy_r2a_disp),
    ):
        y_w4_fb = fn_w4(*w4_f4_args)
    assert r2a_disp_calls == [] and w4_prefill_calls == [1]
    if real_backend == "tpu":
        assert rel_l2(np.asarray(y_w4_fb, dtype=np.float32), ref_full) < 0.28

    w4_prefill_calls.clear()
    r2a_calls.clear()
    with (
        f4_patch_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", _spy_r2a, create=True),
        patch.object(mxfp_moe_pkg, "ep_moe_w4a8_prefill", _spy_w4_prefill),
        patch.object(mxfp_ep_mod, "ep_dispatch_mxfp8_ragged_a2a", _spy_r2a_disp),
        patch.object(mxfp_ep_mod, "mxfp_moe_ffn", _wrap_mxfp_ffn),
    ):
        y_w4_r2a = fn_w4(*w4_f4_args)
    assert r2a_disp_calls == [1] and w4_prefill_calls == [] and len(r2a_calls) == 4
    assert rel_l2(np.asarray(y_w4_r2a, dtype=np.float32), ref_full) < 0.28

    # 4. t_loc=0 with ep_size=2 across CPU/TPU fallback and TPU ragged_a2a (must not hit all_gather(0))
    x_0 = jax.device_put(x_bf[:0], sh_x)
    tw_0 = jax.device_put(top_w[:0], sh_x)
    ti_0 = jax.device_put(ti_j[:0], sh_x)
    fp8_0_args = (x_0, tw_0, ti_0, fp8_args[3], fp8_args[4], fp8_args[5], fp8_args[6])
    w4_0_args = (x_0, tw_0, ti_0, w4_f4_args[3], w4_f4_args[4], w4_f4_args[5], w4_f4_args[6])
    fn_dec_sc = spmd.shard_map_compat(
        jax,
        lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.ep_moe_w4a8_decode_sc(
            hx, tw, ti, w1, sc1, w2_, sc2, ep_axis="ep", ep_size=2, jax=jax, jnp=jnp, lax=jax.lax
        ),
        mesh=mesh2, in_specs=specs, out_specs=P("ep", None),
    )
    y_fp8_0_real = fn_fp8(*fp8_0_args)
    y_dec_0_real = fn_dec_sc(*fp8_0_args)
    assert y_fp8_0_real.shape == (0, h_dim) and y_fp8_0_real.dtype == jnp.float32
    assert y_dec_0_real.shape == (0, h_dim) and y_dec_0_real.dtype == jnp.bfloat16
    if real_backend != "tpu":
        qw_0_args = (x_0, tw_0, ti_0, qw_args[3], qw_args[4], qw_args[5], qw_args[6])
        y_w4_0_cpu = fn_w4(*qw_0_args)
        assert y_w4_0_cpu.shape == (0, h_dim) and y_w4_0_cpu.dtype == jnp.bfloat16
    with (
        f4_patch_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", None, create=True),
    ):
        y_fp8_0_fb = fn_fp8(*fp8_0_args)
        y_w4_0_fb = fn_w4(*w4_0_args)
        y_dec_0_fb = fn_dec_sc(*fp8_0_args)
    assert y_fp8_0_fb.shape == (0, h_dim) and y_fp8_0_fb.dtype == jnp.float32
    assert y_w4_0_fb.shape == (0, h_dim) and y_w4_0_fb.dtype == jnp.bfloat16
    assert y_dec_0_fb.shape == (0, h_dim) and y_dec_0_fb.dtype == jnp.bfloat16
    with (
        f4_patch_ctx,
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", _spy_r2a, create=True),
    ):
        y_fp8_0_r2a = fn_fp8(*fp8_0_args)
        y_w4_0_r2a = fn_w4(*w4_0_args)
        assert y_fp8_0_r2a.shape == (0, h_dim) and y_fp8_0_r2a.dtype == jnp.float32
        assert y_w4_0_r2a.shape == (0, h_dim) and y_w4_0_r2a.dtype == jnp.bfloat16
        if real_backend != "tpu":
            y_w4_0_u8_r2a = fn_w4(*qw_0_args)
            assert y_w4_0_u8_r2a.shape == (0, h_dim) and y_w4_0_u8_r2a.dtype == jnp.bfloat16


def test_fp8_ep_moe_prefill_ragged_m_cap_compaction_and_overflow() -> None:
    """Verify ``fp8_ep_moe_prefill_ragged`` ``m_cap`` compaction, overflow fallback, and preserved guards."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    # 1. Default m_cap sizing & preserved _has_ragged_a2a / select_decode_moe_regime (bs=16) / ep=1 guards
    assert ep_moe._ragged_prefill_m_cap(40960, 8) == 6400
    assert ep_moe._ragged_prefill_m_cap(512, 8) == 256
    assert ep_moe._ragged_prefill_m_cap(16, 2) == 16
    assert ep_moe._has_ragged_a2a(None) is False
    assert ep_moe._has_ragged_a2a(SimpleNamespace(lax=SimpleNamespace(ragged_all_to_all=None))) is False
    assert ep_moe._has_ragged_a2a(SimpleNamespace(lax=SimpleNamespace(ragged_all_to_all=lambda *a, **k: None))) is True

    rng = np.random.default_rng(20261203)
    e_tot, h_dim, i_dim, topk = 8, 256, 128, 2
    w13_bf = jnp.asarray((rng.standard_normal((e_tot, h_dim, 2 * i_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w2_bf = jnp.asarray((rng.standard_normal((e_tot, i_dim, h_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)

    def _quant_fp8_e_k_n(w_bf: Any) -> Tuple[Any, Any]:
        wf = w_bf.astype(jnp.float32)
        sc = (jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), 1e-12) / 448.0).astype(jnp.bfloat16)
        return jnp.clip(wf / sc.astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn), sc[:, :, None, :]

    w13_f8, s13_f8 = _quant_fp8_e_k_n(w13_bf)
    w2_f8, s2_f8 = _quant_fp8_e_k_n(w2_bf)
    with patch.object(jax, "default_backend", lambda: "tpu"):
        assert (
            ep_moe.select_decode_moe_regime(
                16, e_tot, topk, h_dim, i_dim, w13_f8[:2], s13_f8[:2], 4, jax=jax, has_shared=True
            )
            == "lowtok_fused"
        )

    local_calls: list[int] = []
    orig_local = ep_moe._local_w4a8_prefill

    def _spy_local(*a: Any, **k: Any) -> Any:
        local_calls.append(1)
        return orig_local(*a, **k)

    x_ep1 = jnp.asarray(rng.standard_normal((4, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
    tw_ep1 = jnp.full((4, topk), 1.0 / topk, dtype=jnp.bfloat16)
    ti_ep1 = jnp.asarray(np.tile(np.arange(topk, dtype=np.int32), (4, 1)))
    with patch.object(ep_moe, "_local_w4a8_prefill", _spy_local):
        y_ep1 = ep_moe.fp8_ep_moe_prefill_ragged(
            jnp, jax.lax, x_ep1, tw_ep1, ti_ep1, w13_f8, w2_f8, s13_f8, s2_f8, ep_axis="", ep_size=1
        )
        y_ep1_0 = ep_moe.fp8_ep_moe_prefill_ragged(
            jnp, jax.lax, x_ep1[:0], tw_ep1[:0], ti_ep1[:0], w13_f8, w2_f8, s13_f8, s2_f8, ep_axis="", ep_size=1
        )
    assert local_calls == [1] and y_ep1.shape == (4, h_dim) and y_ep1_0.shape == (0, h_dim)

    # 2. 4-device EP compacted path (total_recv <= m_cap) vs boundary overflow (total_recv == m_cap + 1) vs all-skewed
    mesh4 = Mesh(np.array(devs[:4]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh4, P("ep", None)), NamedSharding(mesh4, P("ep"))
    specs = (P("ep", None), P("ep", None), P("ep", None), P("ep"), P("ep"), P("ep"), P("ep"))
    t_glob = 32  # t_loc=8, n_pair=16, buf_cap=64
    x_4 = jnp.asarray(rng.standard_normal((t_glob, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
    tw_4 = jnp.asarray(rng.uniform(0.2, 0.8, (t_glob, topk)).astype(np.float32), dtype=jnp.bfloat16)
    tw_4 = (tw_4.astype(jnp.float32) / jnp.sum(tw_4.astype(jnp.float32), axis=-1, keepdims=True)).astype(jnp.bfloat16)

    ti_bal = np.stack([(np.arange(t_glob) // 4) * 2 % e_tot, ((np.arange(t_glob) // 4) * 2 + 1) % e_tot], axis=1).astype(np.int32)
    ti_over1 = ti_bal.copy()
    ti_over1[8, 0] = 0  # Rank 0 receives 17 rows (> m_cap=16)
    ti_all_r0 = np.tile(np.array([0, 1], dtype=np.int32), (t_glob, 1))  # Rank 0 receives all 64 rows; ranks 1..3 receive 0

    real_backend = str(jax.default_backend())
    orig_backend_fn = jax.default_backend
    orig_tokamax = tokamax_adapter.tokamax_gmm_call
    r2a_impl = jax.lax.ragged_all_to_all if real_backend == "tpu" else _cpu_ragged_all_to_all_fn(jnp, jax.lax)
    traced_lhs_rows: list[int] = []

    def _wrap_tokamax(*a: Any, **k: Any) -> Any:
        traced_lhs_rows.append(int(k["lhs"].shape[0]))
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_tokamax(*a, **k)

    def _make_fn(cap_arg: Optional[int]) -> Any:
        return jax.jit(
            spmd.shard_map_compat(
                jax,
                lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.fp8_ep_moe_prefill_ragged(
                    jnp, jax.lax, hx, tw, ti, w1, w2_, sc1, sc2, ep_axis="ep", ep_size=4, m_cap=cap_arg
                ),
                mesh=mesh4, in_specs=specs, out_specs=P("ep", None),
            )
        )

    fn_comp = _make_fn(16)
    fn_full = _make_fn(64)
    w_args = (jax.device_put(w13_f8, sh_e), jax.device_put(s13_f8, sh_e), jax.device_put(w2_f8, sh_e), jax.device_put(s2_f8, sh_e))
    x_put, tw_put = jax.device_put(x_4, sh_x), jax.device_put(tw_4, sh_x)

    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", r2a_impl, create=True),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _wrap_tokamax),
    ):
        for idx, ti_np in enumerate((ti_bal, ti_over1, ti_all_r0)):
            args = (x_put, tw_put, jax.device_put(jnp.asarray(ti_np, jnp.int32), sh_x), *w_args)
            if idx == 0:
                traced_lhs_rows.clear()
                hlo_txt = fn_comp.lower(*args).as_text()
                assert traced_lhs_rows.count(16) == 2 and traced_lhs_rows.count(64) == 2
                assert ("stablehlo.if" in hlo_txt or "stablehlo.case" in hlo_txt or "conditional" in hlo_txt)
            y_c = np.asarray(fn_comp(*args), dtype=np.float32)
            y_u = np.asarray(fn_full(*args), dtype=np.float32)
            assert np.all(np.isfinite(y_c))
            np.testing.assert_allclose(y_c, y_u, rtol=1e-2, atol=1e-2)

    # 3. 8-device default m_cap=None with n_pair=64 -> m_cap=256 (< buf_cap=512)
    mesh8 = Mesh(np.array(devs[:8]), axis_names=("ep",))
    sh8_x, sh8_e = NamedSharding(mesh8, P("ep", None)), NamedSharding(mesh8, P("ep"))
    t8, k8, e8 = 256, 2, 16  # t_loc=32, n_pair=64, buf_cap=512, default m_cap=256
    w13_8 = jnp.concatenate([w13_f8, w13_f8], axis=0)
    s13_8 = jnp.concatenate([s13_f8, s13_f8], axis=0)
    w2_8 = jnp.concatenate([w2_f8, w2_f8], axis=0)
    s2_8 = jnp.concatenate([s2_f8, s2_f8], axis=0)
    x_8 = jnp.asarray(rng.standard_normal((t8, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
    tw_8 = jnp.full((t8, k8), 1.0 / k8, dtype=jnp.bfloat16)
    ti_8 = jnp.asarray(((np.arange(t8)[:, None] + np.arange(k8)[None, :]) % e8).astype(np.int32))
    args8 = (
        jax.device_put(x_8, sh8_x), jax.device_put(tw_8, sh8_x), jax.device_put(ti_8, sh8_x),
        jax.device_put(w13_8, sh8_e), jax.device_put(s13_8, sh8_e), jax.device_put(w2_8, sh8_e), jax.device_put(s2_8, sh8_e),
    )
    fn8_def = jax.jit(
        spmd.shard_map_compat(
            jax,
            lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.fp8_ep_moe_prefill_ragged(
                jnp, jax.lax, hx, tw, ti, w1, w2_, sc1, sc2, ep_axis="ep", ep_size=8
            ),
            mesh=mesh8, in_specs=specs, out_specs=P("ep", None),
        )
    )
    w13_8_f = np.concatenate([np.asarray(w13_bf, np.float32), np.asarray(w13_bf, np.float32)], axis=0)
    w2_8_f = np.concatenate([np.asarray(w2_bf, np.float32), np.asarray(w2_bf, np.float32)], axis=0)
    ti_8_np, tw_8_np, x_8_np = np.asarray(ti_8), np.asarray(tw_8, np.float32), np.asarray(x_8, np.float32)
    ref8 = np.zeros_like(x_8_np)
    for t_i in range(t8):
        for k_i in range(k8):
            eid = int(ti_8_np[t_i, k_i])
            gu = x_8_np[t_i] @ w13_8_f[eid]
            g_p, u_p = gu[:i_dim], gu[i_dim:]
            ref8[t_i] += tw_8_np[t_i, k_i] * (((g_p / (1.0 + np.exp(-g_p))) * u_p) @ w2_8_f[eid])
    traced_lhs_rows.clear()
    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", r2a_impl, create=True),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _wrap_tokamax),
    ):
        y8_def = np.asarray(fn8_def(*args8), dtype=np.float32)
        assert 256 in traced_lhs_rows and 512 in traced_lhs_rows
    assert np.all(np.isfinite(y8_def)) and rel_l2(y8_def, ref8) < 0.25


def test_fp8_ep_moe_prefill_ragged_no_scatter_e0200_regression() -> None:
    """Prevent TPU7x E0200 ``scatter_custom_fusion`` regression in ``fp8_ep_moe_prefill_ragged``."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    # 1. AST guard: _run_cap must use jnp.argsort(r_order) gather + concat, never .at[r_order].set(...)
    tree = ast.parse(inspect.getsource(ep_moe.fp8_ep_moe_prefill_ragged))
    run_caps = [n for n in ast.walk(tree) if type(n) is ast.FunctionDef and n.name == "_run_cap"]
    assert len(run_caps) == 1
    rc_node = run_caps[0]
    attrs_in_rc = [n.attr for n in ast.walk(rc_node) if type(n) is ast.Attribute]
    assert "at" not in attrs_in_rc and "set" not in attrs_in_rc, f"forbidden scatter in _run_cap: {attrs_in_rc}"
    assert any(
        type(n) is ast.Call and type(n.func) is ast.Attribute and n.func.attr == "argsort"
        and len(n.args) == 1 and type(n.args[0]) is ast.Name and n.args[0].id == "r_order"
        for n in ast.walk(rc_node)
    ), "expected inverse permutation jnp.argsort(r_order) in _run_cap"
    assert any(
        type(n) is ast.Call and type(n.func) is ast.Attribute and n.func.attr == "concatenate"
        for n in ast.walk(rc_node)
    ), "expected jnp.concatenate tail zero-padding in _run_cap"

    # 2. StableHLO + uniform_experts parity (atol=1e-2) across balanced, m_cap+1, and full buf_cap skew
    mesh4 = Mesh(np.array(devs[:4]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh4, P("ep", None)), NamedSharding(mesh4, P("ep"))
    specs = (P("ep", None), P("ep", None), P("ep", None), P("ep"), P("ep"), P("ep"), P("ep"))
    rng = np.random.default_rng(2026120302)
    e_tot, h_dim, i_dim, t_glob, topk = 8, 256, 128, 32, 2  # t_loc=8, n_pair=16, buf_cap=64
    w13_1 = jnp.asarray((rng.standard_normal((1, h_dim, 2 * i_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w2_1 = jnp.asarray((rng.standard_normal((1, i_dim, h_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w13_u_bf, w2_u_bf = jnp.repeat(w13_1, e_tot, axis=0), jnp.repeat(w2_1, e_tot, axis=0)

    def _quant_fp8(w_bf: Any) -> Tuple[Any, Any]:
        wf = w_bf.astype(jnp.float32)
        sc = (jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), 1e-12) / 448.0).astype(jnp.bfloat16)
        return jnp.clip(wf / sc.astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn), sc[:, :, None, :]

    w13_u, s13_u = _quant_fp8(w13_u_bf)
    w2_u, s2_u = _quant_fp8(w2_u_bf)
    x_4 = jnp.asarray(rng.standard_normal((t_glob, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
    tw_4 = jnp.asarray(rng.uniform(0.2, 0.8, (t_glob, topk)).astype(np.float32), dtype=jnp.bfloat16)
    tw_4 = (tw_4.astype(jnp.float32) / jnp.sum(tw_4.astype(jnp.float32), axis=-1, keepdims=True)).astype(jnp.bfloat16)

    ti_bal = np.stack([(np.arange(t_glob) // 4) * 2 % e_tot, ((np.arange(t_glob) // 4) * 2 + 1) % e_tot], axis=1).astype(np.int32)
    ti_over1 = ti_bal.copy()
    ti_over1[8, 0] = 0  # rank 0 receives 17 rows (m_cap + 1)
    ti_skew = np.tile(np.array([0, 1], dtype=np.int32), (t_glob, 1))  # rank 0 receives all 64 rows (buf_cap)

    gu_ref = np.asarray(x_4, dtype=np.float32) @ np.asarray(w13_1[0], dtype=np.float32)
    g_p, u_p = gu_ref[:, :i_dim], gu_ref[:, i_dim:]
    ref_uniform = ((g_p / (1.0 + np.exp(-g_p))) * u_p) @ np.asarray(w2_1[0], dtype=np.float32)

    orig_backend_fn, orig_tokamax = jax.default_backend, tokamax_adapter.tokamax_gmm_call
    r2a_impl = jax.lax.ragged_all_to_all if str(jax.default_backend()) == "tpu" else _cpu_ragged_all_to_all_fn(jnp, jax.lax)

    def _wrap_tokamax(*a: Any, **k: Any) -> Any:
        with patch.object(jax, "default_backend", orig_backend_fn):
            return orig_tokamax(*a, **k)

    def _make_fn(cap_arg: int) -> Any:
        return jax.jit(
            spmd.shard_map_compat(
                jax,
                lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.fp8_ep_moe_prefill_ragged(
                    jnp, jax.lax, hx, tw, ti, w1, w2_, sc1, sc2, ep_axis="ep", ep_size=4, m_cap=cap_arg
                ),
                mesh=mesh4, in_specs=specs, out_specs=P("ep", None),
            )
        )

    fn_comp, fn_full = _make_fn(16), _make_fn(64)
    base_args = (
        jax.device_put(x_4, sh_x), jax.device_put(tw_4, sh_x),
        jax.device_put(w13_u, sh_e), jax.device_put(s13_u, sh_e),
        jax.device_put(w2_u, sh_e), jax.device_put(s2_u, sh_e),
    )
    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", r2a_impl, create=True),
        patch.object(tokamax_adapter, "tokamax_gmm_call", _wrap_tokamax),
    ):
        for idx, ti_np in enumerate((ti_bal, ti_over1, ti_skew)):
            args = (base_args[0], base_args[1], jax.device_put(jnp.asarray(ti_np, jnp.int32), sh_x), *base_args[2:])
            if idx == 0:
                lines = fn_comp.lower(*args).as_text().splitlines()
                c0 = next(i for i, ln in enumerate(lines) if '"stablehlo.case"' in ln or '"stablehlo.if"' in ln)
                ind = lines[c0][: len(lines[c0]) - len(lines[c0].lstrip())]
                c1 = next(i for i in range(c0 + 1, len(lines)) if lines[i].startswith(f"{ind}}}) :"))
                case_blk = "\n".join(lines[c0 : c1 + 1])
                bf16_scatters = [ln for ln in case_blk.splitlines() if "stablehlo.scatter" in ln and "bf16" in ln]
                assert bf16_scatters == [], f"unexpected 2D bf16 scatter inside conditional: {bf16_scatters}"
                assert case_blk.count("@argsort") >= 4 and '"stablehlo.gather"' in case_blk
                assert "(tensor<16x256xbf16>, tensor<48x256xbf16>) -> tensor<64x256xbf16>" in case_blk
            y_c = np.asarray(fn_comp(*args), dtype=np.float32)
            y_u = np.asarray(fn_full(*args), dtype=np.float32)
            assert np.all(np.isfinite(y_c)) and rel_l2(y_c, ref_uniform) < 0.25
            np.testing.assert_allclose(y_c, y_u, rtol=1e-2, atol=1e-2)


def test_fp8_ep_moe_prefill_ragged_fp8_passthrough_parity() -> None:
    """Verify w13 tokamax_gmm_call receives FP8 recv_xq directly (maybe_quantize_lhs=False) with exact parity."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    mesh4 = Mesh(np.array(devs[:4]), axis_names=("ep",))
    sh_x, sh_e = NamedSharding(mesh4, P("ep", None)), NamedSharding(mesh4, P("ep"))
    specs = (P("ep", None), P("ep", None), P("ep", None), P("ep"), P("ep"), P("ep"), P("ep"))
    rng = np.random.default_rng(2026120399)
    e_tot, h_dim, i_dim, t_glob, topk = 8, 256, 128, 32, 2
    w13_1 = jnp.asarray((rng.standard_normal((1, h_dim, 2 * i_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w2_1 = jnp.asarray((rng.standard_normal((1, i_dim, h_dim)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
    w13_u_bf, w2_u_bf = jnp.repeat(w13_1, e_tot, axis=0), jnp.repeat(w2_1, e_tot, axis=0)
    quant = lambda w: (lambda wf: (lambda sc: (jnp.clip(wf / sc.astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn), sc[:, :, None, :]))((jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), 1e-12) / 448.0).astype(jnp.bfloat16)))(w.astype(jnp.float32))
    w13_u, s13_u = quant(w13_u_bf)
    w2_u, s2_u = quant(w2_u_bf)
    x_4 = jnp.asarray(rng.standard_normal((t_glob, h_dim)).astype(np.float32), dtype=jnp.bfloat16)
    tw_4 = jnp.full((t_glob, topk), 0.5, dtype=jnp.bfloat16)
    ti_4 = jnp.stack([(np.arange(t_glob) // 4) * 2 % e_tot, ((np.arange(t_glob) // 4) * 2 + 1) % e_tot], axis=1).astype(np.int32)
    gu_ref = np.asarray(x_4, dtype=np.float32) @ np.asarray(w13_1[0], dtype=np.float32)
    ref = ((gu_ref[:, :i_dim] / (1.0 + np.exp(-gu_ref[:, :i_dim]))) * gu_ref[:, i_dim:]) @ np.asarray(w2_1[0], dtype=np.float32)

    orig_backend, orig_tokamax = jax.default_backend, tokamax_adapter.tokamax_gmm_call
    r2a_impl = jax.lax.ragged_all_to_all if str(jax.default_backend()) == "tpu" else _cpu_ragged_all_to_all_fn(jnp, jax.lax)
    call_sigs: list[tuple[str, Any, Any, Any]] = []

    def _spy_tokamax(*a: Any, **k: Any) -> Any:
        call_sigs.append((str(k["lhs"].dtype), k.get("maybe_quantize_lhs"), k.get("lhs_quant_dtype"), k.get("fuse_act")))
        with patch.object(jax, "default_backend", orig_backend):
            return orig_tokamax(*a, **k)

    fn = jax.jit(spmd.shard_map_compat(
        jax,
        lambda hx, tw, ti, w1, sc1, w2_, sc2: ep_moe.fp8_ep_moe_prefill_ragged(jnp, jax.lax, hx, tw, ti, w1, w2_, sc1, sc2, ep_axis="ep", ep_size=4),
        mesh=mesh4, in_specs=specs, out_specs=P("ep", None),
    ))
    with patch.object(jax, "default_backend", lambda: "tpu"), patch.object(jax.lax, "ragged_all_to_all", r2a_impl, create=True), patch.object(tokamax_adapter, "tokamax_gmm_call", _spy_tokamax):
        y = np.asarray(fn(jax.device_put(x_4, sh_x), jax.device_put(tw_4, sh_x), jax.device_put(jnp.asarray(ti_4), sh_x), jax.device_put(w13_u, sh_e), jax.device_put(s13_u, sh_e), jax.device_put(w2_u, sh_e), jax.device_put(s2_u, sh_e)), dtype=np.float32)

    assert any(dt == "float8_e4m3fn" and mq is False and lq is None and fa is None for dt, mq, lq, fa in call_sigs)
    assert np.all(np.isfinite(y)) and rel_l2(y, ref) < 0.25


def test_ep_moe_w4a8_decode_sc_passes_zero_initialize_true() -> None:
    """Bug #2 regression: ep_moe_w4a8_decode_sc must pass zero_initialize=True to tokamax_gmm_call."""
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    rng = np.random.default_rng(20261204)
    t_loc, hidden, inter, n_exp, topk = 4, 128, 128, 4, 2
    h = jnp.asarray(rng.standard_normal((t_loc, hidden)).astype(np.float32), dtype=jnp.bfloat16)
    tw = jnp.full((t_loc, topk), 0.5, dtype=jnp.float32)
    ti = jnp.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=jnp.int32)
    w13 = jnp.ones((n_exp, hidden, 2 * inter), dtype=jnp.float8_e4m3fn)
    w2 = jnp.ones((n_exp, inter, hidden), dtype=jnp.float8_e4m3fn)
    s13 = jnp.ones((n_exp, 1, 1, 2 * inter), dtype=jnp.float32)
    s2 = jnp.ones((n_exp, 1, 1, hidden), dtype=jnp.float32)
    seen_zero_init, orig_gmm = [], tokamax_adapter.tokamax_gmm_call

    def _spy(*a: Any, **k: Any) -> Any:
        seen_zero_init.append(k["zero_initialize"] if "zero_initialize" in k else None)
        return orig_gmm(*a, **k)

    with patch.object(tokamax_adapter, "tokamax_gmm_call", _spy):
        out = ep_moe.ep_moe_w4a8_decode_sc(h, tw, ti, w13, s13, w2, s2, ep_axis=None, ep_size=1, jax=jax, jnp=jnp, lax=jax.lax)
    assert len(seen_zero_init) == 2 and all(z is True for z in seen_zero_init)
    assert out.shape == (t_loc, hidden) and np.all(np.isfinite(np.asarray(out, dtype=np.float32)))
