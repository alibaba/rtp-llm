# -*- coding: utf-8 -*-
"""CPU-JAX unit & 8-device EP/W4A8 parity test for mxfp_moe kernels."""

from __future__ import annotations

import tracemalloc
from typing import Any, Optional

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
