# -*- coding: utf-8 -*-
"""CPU & CPU-JAX tests for ModelOpt NVFP4 g16 MoE kernels, EP dispatch, and Pallas meta/sublane carry."""

from __future__ import annotations

from typing import Any, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import rel_l2, require_jax
from rtp_llm.tpu.worker.kernels.gmm import _pallas_gmm_common as pgc
from rtp_llm.tpu.worker.kernels.nvfp4_moe import (
    NVFP4_GROUP_SIZE,
    concat_gate_up_nvfp4,
    dequant_nvfp4_g16,
    dequant_nvfp4_g16_np,
    ep_nvfp4_moe_decode,
    ep_nvfp4_moe_prefill,
    fold_nvfp4_g16_scales_np,
    has_native_fp4,
    nvfp4_ep_moe_forward,
    nvfp4_gmm,
    nvfp4_gmm_ref,
    nvfp4_moe_ffn,
    pack_nvfp4_kn_u8_np,
    pack_nvfp4_to_tpu_rhs,
    quantize_activations_nvfp4,
    validate_nvfp4_scales,
)
from rtp_llm.tpu.worker.kernels.nvfp4_moe import kernels as nv_kernels
from rtp_llm.tpu.worker.models.qwen38.batch_types import MoeLayerWeights
from rtp_llm.tpu.worker.quant.fp8 import decode_e4m3, encode_e4m3


def _make_nvfp4_tensor(
    rng: np.random.Generator, shape_nk: Tuple[int, int], *, scale_2_val: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create random ModelOpt NVFP4 weight bundle (q_u8, weight_scale_u8, weight_scale_2, input_scale)."""
    n_dim, k_dim = shape_nk
    assert k_dim % NVFP4_GROUP_SIZE == 0
    lo_idx = rng.integers(0, 16, size=(n_dim, k_dim // 2), dtype=np.uint8)
    hi_idx = rng.integers(0, 16, size=(n_dim, k_dim // 2), dtype=np.uint8)
    q_u8 = (lo_idx | (hi_idx << np.uint8(4))).astype(np.uint8)
    ws_f32 = rng.uniform(0.05, 2.0, size=(n_dim, k_dim // NVFP4_GROUP_SIZE)).astype(np.float32)
    ws_u8 = encode_e4m3(ws_f32)
    ws2 = np.array([scale_2_val], dtype=np.float32)
    in_s = np.array([rng.uniform(0.2, 1.5)], dtype=np.float32)
    return q_u8, ws_u8, ws2, in_s


def test_nvfp4_nibble_k640_gmm_ep_and_activation_quant() -> None:
    """Verify ModelOpt nibble order, K=640 GMM/FFN, EP prefill/decode dispatch, and activation quantization."""
    jax, jnp, _ = require_jax(1)
    lax = jax.lax

    q = np.zeros((1, 16 // 2), dtype=np.uint8)
    q[0, 0] = 0x21
    q[0, 1] = 0xFB
    ws_u8 = encode_e4m3(np.array([[2.0]], dtype=np.float32))
    ws2 = np.array([0.25], dtype=np.float32)
    deq = dequant_nvfp4_g16_np(q, ws_u8, ws2)
    eff = float(decode_e4m3(ws_u8)[0, 0]) * 0.25
    np.testing.assert_allclose(deq[0, :4], np.array([0.5, 1.0, -1.5, -6.0]) * eff, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(deq[0, 4:], 0.0, atol=1e-7)

    rng = np.random.default_rng(20261130)
    wq, ws, ws2, ins = _make_nvfp4_tensor(rng, (128, 640), scale_2_val=0.37)
    validate_nvfp4_scales(wq, ws, ws2, input_scale=ins, expected_nk=(128, 640))
    ref_nk = dequant_nvfp4_g16_np(wq, ws, ws2)
    w_kn_u8 = pack_nvfp4_kn_u8_np(wq)
    sc_kn_f32 = fold_nvfp4_g16_scales_np(ws, ws2, to_bf16_u16=False)
    got_kn = np.asarray(dequant_nvfp4_g16(jnp.asarray(w_kn_u8), jnp.asarray(sc_kn_f32), layout="kn"))
    np.testing.assert_allclose(got_kn, ref_nk.T, rtol=1e-5, atol=1e-5)

    sc_bf16_u16 = fold_nvfp4_g16_scales_np(ws, ws2, to_bf16_u16=True)
    sc_bf16_f32 = (sc_bf16_u16.astype(np.uint32) << 16).view(np.float32)
    got_bf16 = np.asarray(dequant_nvfp4_g16(jnp.asarray(w_kn_u8), jnp.asarray(sc_bf16_f32), layout="kn"))
    assert rel_l2(got_bf16, ref_nk.T) < 5e-3

    with pytest.raises(ValueError, match="uint8"):
        validate_nvfp4_scales(wq.astype(np.int8), ws, ws2)
    with pytest.raises(ValueError, match="weight_scale shape"):
        validate_nvfp4_scales(wq, ws[:, :-1], ws2)
    with pytest.raises(ValueError, match="weight_scale_2"):
        validate_nvfp4_scales(wq, ws, np.array([0.0], dtype=np.float32))
    with pytest.raises(ValueError, match="input_scale"):
        validate_nvfp4_scales(wq, ws, ws2, input_scale=np.array([-1.0], dtype=np.float32))

    # Gate+up concat with distinct weight_scale_2 + K=640 GMM/MoE FFN
    gw0, gs0, gs2_0, _ = _make_nvfp4_tensor(rng, (64, 256), scale_2_val=0.125)
    uw0, us0, us2_0, _ = _make_nvfp4_tensor(rng, (64, 256), scale_2_val=3.5)
    c13_q, c13_s = concat_gate_up_nvfp4(gw0, gs0, gs2_0, uw0, us0, us2_0, to_bf16_u16=False)
    np.testing.assert_allclose(
        np.asarray(dequant_nvfp4_g16(jnp.asarray(c13_q), jnp.asarray(c13_s), layout="kn")),
        np.concatenate([dequant_nvfp4_g16_np(gw0, gs0, gs2_0).T, dequant_nvfp4_g16_np(uw0, us0, us2_0).T], axis=-1),
        rtol=1e-5,
        atol=1e-5,
    )

    num_e, hidden, inter, m_tokens = 4, 256, 640, 11
    group_sizes = np.array([3, 0, 5, 3], dtype=np.int32)
    w13_q_list, s13_list, w2_q_list, s2_list, w13_ref, w2_ref = [], [], [], [], [], []
    for e in range(num_e):
        gw, gs, gs2, _ = _make_nvfp4_tensor(rng, (inter, hidden), scale_2_val=0.15 + 0.05 * e)
        uw, us, us2, _ = _make_nvfp4_tensor(rng, (inter, hidden), scale_2_val=0.35 - 0.03 * e)
        dw, ds, ds2, _ = _make_nvfp4_tensor(rng, (hidden, inter), scale_2_val=0.22 + 0.02 * e)
        w13_q, s13 = concat_gate_up_nvfp4(gw, gs, gs2, uw, us, us2, to_bf16_u16=False)
        w13_q_list.append(w13_q)
        s13_list.append(s13)
        w2_q_list.append(pack_nvfp4_kn_u8_np(dw))
        s2_list.append(fold_nvfp4_g16_scales_np(ds, ds2, to_bf16_u16=False))
        w13_ref.append(
            np.concatenate(
                [dequant_nvfp4_g16_np(gw, gs, gs2).T, dequant_nvfp4_g16_np(uw, us, us2).T],
                axis=-1,
            )
        )
        w2_ref.append(dequant_nvfp4_g16_np(dw, ds, ds2).T)

    w13_q_st, s13_st = np.stack(w13_q_list, axis=0), np.stack(s13_list, axis=0)
    w2_q_st, s2_st = np.stack(w2_q_list, axis=0), np.stack(s2_list, axis=0)
    x = rng.normal(0.0, 0.5, size=(m_tokens, hidden)).astype(np.float32)

    np_out = np.zeros((m_tokens, hidden), dtype=np.float32)
    off = 0
    for e, cnt in enumerate(group_sizes.tolist()):
        if cnt > 0:
            gu = x[off : off + cnt] @ w13_ref[e]
            g_part, u_part = gu[:, :inter], gu[:, inter:]
            act = (g_part / (1.0 + np.exp(-np.clip(g_part, -80.0, 80.0)))) * u_part
            np_out[off : off + cnt] = act @ w2_ref[e]
            off += cnt

    ffn_out = np.asarray(
        nvfp4_moe_ffn(
            jnp.asarray(x),
            jnp.asarray(w13_q_st),
            jnp.asarray(s13_st),
            jnp.asarray(w2_q_st),
            jnp.asarray(s2_st),
            jnp.asarray(group_sizes),
            activation="silu",
            out_dtype=jnp.float32,
        )
    )
    np.testing.assert_allclose(ffn_out, np_out, rtol=1e-3, atol=1e-3)
    assert (
        np.asarray(
            nvfp4_gmm(
                jnp.asarray(x),
                jnp.asarray(w13_q_st),
                jnp.asarray(s13_st),
                jnp.asarray(group_sizes),
                out_dtype=jnp.float32,
            )
        ).shape
        == (m_tokens, 2 * inter)
    )

    # EP prefill & decode dispatch parity with BF16 shared expert
    ep_h, ep_i, ep_sh, ep_e, topk, n_tok = 64, 32, 16, 4, 2, 5
    cfg = qck.q38_nvfp4_config(
        _text={
            "hidden_size": ep_h,
            "moe_intermediate_size": ep_i,
            "shared_expert_intermediate_size": ep_sh,
            "num_experts": ep_e,
            "num_experts_per_tok": topk,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        },
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "with_input_scale": True,
        },
    )
    ew13_q, es13, ew2_q, es2, ew13_ref, ew2_ref = [], [], [], [], [], []
    for e in range(ep_e):
        gw, gs, gs2, _ = _make_nvfp4_tensor(rng, (ep_i, ep_h), scale_2_val=0.2 + 0.05 * e)
        uw, us, us2, _ = _make_nvfp4_tensor(rng, (ep_i, ep_h), scale_2_val=0.4)
        dw, ds, ds2, _ = _make_nvfp4_tensor(rng, (ep_h, ep_i), scale_2_val=0.3)
        q13, sc13 = concat_gate_up_nvfp4(gw, gs, gs2, uw, us, us2, to_bf16_u16=False)
        ew13_q.append(q13)
        es13.append(sc13)
        ew2_q.append(pack_nvfp4_kn_u8_np(dw))
        es2.append(fold_nvfp4_g16_scales_np(ds, ds2, to_bf16_u16=False))
        ew13_ref.append(
            np.concatenate(
                [dequant_nvfp4_g16_np(gw, gs, gs2).T, dequant_nvfp4_g16_np(uw, us, us2).T],
                axis=-1,
            )
        )
        ew2_ref.append(dequant_nvfp4_g16_np(dw, ds, ds2).T)

    ew13_q_j, es13_j = jnp.asarray(np.stack(ew13_q)), jnp.asarray(np.stack(es13))
    ew2_q_j, es2_j = jnp.asarray(np.stack(ew2_q)), jnp.asarray(np.stack(es2))
    gate = rng.normal(0.0, 0.2, (ep_e, ep_h)).astype(np.float32)
    sh_g = rng.normal(0.0, 0.2, (ep_sh, ep_h)).astype(np.float32)
    sh_u = rng.normal(0.0, 0.2, (ep_sh, ep_h)).astype(np.float32)
    sh_d = rng.normal(0.0, 0.2, (ep_h, ep_sh)).astype(np.float32)
    sh_gate = rng.normal(0.0, 0.2, (1, ep_h)).astype(np.float32)
    moe_w = MoeLayerWeights(
        gate=jnp.asarray(gate),
        experts={},
        shared=(jnp.asarray(sh_g), jnp.asarray(sh_u), jnp.asarray(sh_d)),
        shared_gate=jnp.asarray(sh_gate),
    )
    xe = rng.normal(0.0, 0.4, (n_tok, ep_h)).astype(np.float32)
    pre_out = np.asarray(
        ep_nvfp4_moe_prefill(
            jnp, lax, cfg, moe_w, ew13_q_j, ew2_q_j, es13_j, es2_j, jnp.asarray(xe),
            ep_axis="b", ep_size=1, sharded_tokens=False,
        )
    )
    dec_out = np.asarray(
        ep_nvfp4_moe_decode(
            jnp, lax, cfg, moe_w, ew13_q_j, ew2_q_j, es13_j, es2_j, jnp.asarray(xe),
            ep_axis="b", ep_size=1, sharded_tokens=False,
        )
    )
    np.testing.assert_allclose(pre_out, dec_out, rtol=1e-6, atol=1e-6)

    logits = xe @ gate.T
    top_ids = np.argsort(-logits, axis=-1, kind="stable")[:, :topk]
    top_l = np.take_along_axis(logits, top_ids, axis=-1)
    top_e = np.exp(top_l - np.max(top_l, axis=-1, keepdims=True))
    top_w = top_e / np.sum(top_e, axis=-1, keepdims=True)
    routed_ref = np.zeros_like(xe)
    for t_i in range(n_tok):
        for k_i in range(topk):
            eid = int(top_ids[t_i, k_i])
            gu = xe[t_i] @ ew13_ref[eid]
            gp, up = gu[:ep_i], gu[ep_i:]
            routed_ref[t_i] += ((gp / (1.0 + np.exp(-gp))) * up @ ew2_ref[eid]) * top_w[t_i, k_i]
    sg = xe @ sh_g.T
    sh_ref = ((sg / (1.0 + np.exp(-sg))) * (xe @ sh_u.T) @ sh_d.T) * (1.0 / (1.0 + np.exp(-(xe @ sh_gate.T))))
    assert rel_l2(pre_out, routed_ref + sh_ref) < 5e-3

    fwd = np.asarray(
        nvfp4_ep_moe_forward(
            jnp.asarray(xe), jnp.asarray(top_w), jnp.asarray(top_ids),
            ew13_q_j, es13_j, ew2_q_j, es2_j, ep_size=1, sharded_tokens=False,
        )
    )
    np.testing.assert_allclose(fwd, routed_ref, rtol=5e-3, atol=5e-3)

    # Activation quantization parity & edge cases
    xa = rng.normal(0.0, 1.5, size=(4, 64)).astype(np.float32)
    q_val, grp_scale = quantize_activations_nvfp4(jnp.asarray(xa))
    q_np, s_np = np.asarray(q_val), np.asarray(grp_scale)
    assert q_np.shape == (4, 64) and s_np.shape == (4, 4, 1)
    assert set(np.unique(np.abs(q_np))).issubset({0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0})
    assert rel_l2((q_np.reshape(4, 4, 16) * s_np).reshape(4, 64), xa) < 0.25
    q_s, s_s = quantize_activations_nvfp4(jnp.asarray(xa), input_scale=jnp.float32(0.25))
    np.testing.assert_allclose(np.asarray(q_s), q_np, atol=1e-6)
    np.testing.assert_allclose(np.asarray(s_s), s_np, rtol=1e-5, atol=1e-6)
    qz, sz = quantize_activations_nvfp4(jnp.zeros((2, 32), dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(qz))) and np.all(np.isfinite(np.asarray(sz)))
    np.testing.assert_allclose(np.asarray(qz), 0.0, atol=1e-7)
    with pytest.raises(ValueError, match="divisible by 16"):
        quantize_activations_nvfp4(jnp.zeros((2, 24), dtype=jnp.float32))


def test_nvfp4_pallas_meta_unaligned_smem_sublane_carry_and_pack_idempotency() -> None:
    """Verify shared Pallas GMM meta, unaligned SMEM max_gm sizing, sublane carry, and pack idempotency."""
    jax, jnp, _ = require_jax(1)
    from jax.experimental import pallas as pl

    meta_cls = nv_kernels._nvfp4_meta_cls()
    assert meta_cls is pgc.pallas_gmm_meta_cls()
    m_inst = meta_cls(group_id=jnp.zeros((4,), jnp.int32), m_offset=jnp.zeros((5,), jnp.int32))
    leaves, treedef = jax.tree_util.tree_flatten(m_inst)
    m_rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert len(leaves) == 2 and m_rebuilt.m_offset.shape == (5,) and m_rebuilt.group_id.shape == (4,)

    bs_3d = pl.BlockSpec((16, 8, 128), lambda ni, gm, k: (0, 0, ni))
    fn_arity = pl.pallas_call(
        lambda o: None,
        grid=(1, 1, 1),
        out_specs=bs_3d,
        out_shape=jax.ShapeDtypeStruct((16, 8, 128), jnp.bfloat16),
    )
    assert jax.eval_shape(fn_arity).shape == (16, 8, 128)

    class _ArrRef:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __getitem__(self, idx: Any) -> Any:
            return jnp.asarray(self._arr[int(idx)])

        def __setitem__(self, idx: Any, val: Any) -> None:
            self._arr[int(idx)] = int(np.asarray(val))

    def _py_fori(lo: Any, hi: Any, body: Any, init: Any) -> Any:
        val = init
        for i in range(int(lo), int(hi)):
            val = body(i, val)
        return val

    tile_m, tile_k, tile_n, sublane = 128, 128, 128, 8
    num_sub_rows = tile_m // sublane
    rng = np.random.default_rng(202611301)

    # Worst-case unaligned SMEM sizing stress: non-zero start_m % sublane causes advance = tile_m - sublane + 1
    gs_unaligned = np.asarray([1, 241, 1, 241], dtype=np.int32)
    m_pad_u = pgc.align_to(int(gs_unaligned.sum()), max(tile_m, sublane))
    max_gm_u = len(gs_unaligned) + ((m_pad_u + (tile_m - sublane)) // max(1, tile_m - sublane + 1))
    meta_u = meta_cls(
        group_id=_ArrRef(np.full((max_gm_u,), -1, dtype=np.int32)),
        m_offset=_ArrRef(np.full((max_gm_u + 1,), -1, dtype=np.int32)),
    )
    num_gm_u = int(
        pgc.fill_gmm_meta(
            jnp.asarray(gs_unaligned), meta_u, e_num=len(gs_unaligned),
            tile_m=tile_m, sublane=sublane, fori_fn=_py_fori,
        )
    )
    assert 0 < num_gm_u <= max_gm_u and int(meta_u.m_offset._arr[num_gm_u]) == int(gs_unaligned.sum())

    cases = [
        (15, [3, 12]),
        (141, [136, 5]),
        (136, [136, 0]),
        (136, [0, 7]),
        (136, [0, 0]),
        (16, [2, 3, 4, 0]),
    ]
    k_dim, n_dim = 640, 256
    for m_orig, gs_list in cases:
        e_num = len(gs_list)
        wq_list, ws_list = [], []
        for _ in range(e_num):
            wq, ws, ws2, _ = _make_nvfp4_tensor(rng, (n_dim, k_dim), scale_2_val=0.3)
            wq_list.append(pack_nvfp4_kn_u8_np(wq))
            ws_list.append(fold_nvfp4_g16_scales_np(ws, ws2, to_bf16_u16=False))
        w_q_st, w_s_st = np.stack(wq_list, axis=0), np.stack(ws_list, axis=0)
        lhs = rng.normal(0.0, 0.3, size=(m_orig, k_dim)).astype(np.float32)
        gs_arr = np.asarray(gs_list, dtype=np.int32)

        ref_out = np.asarray(
            nvfp4_gmm_ref(jnp.asarray(lhs), jnp.asarray(w_q_st), jnp.asarray(w_s_st), jnp.asarray(gs_arr), out_dtype=jnp.float32)
        )
        xla_out = np.asarray(
            nvfp4_gmm(jnp.asarray(lhs), jnp.asarray(w_q_st), jnp.asarray(w_s_st), jnp.asarray(gs_arr), out_dtype=jnp.float32, impl="xla")
        )
        assert rel_l2(xla_out, ref_out) < 5e-3

        m_pad = nv_kernels._align_to(max(m_orig, 1), max(tile_m, sublane))
        max_gm = e_num + ((m_pad + (tile_m - sublane)) // max(1, tile_m - sublane + 1))
        meta_ref = meta_cls(
            group_id=_ArrRef(np.full((max_gm,), -1, dtype=np.int32)),
            m_offset=_ArrRef(np.full((max_gm + 1,), -1, dtype=np.int32)),
        )
        num_gm = int(
            nv_kernels._fill_nvfp4_meta(
                jnp.asarray(gs_arr), meta_ref, e_num=e_num, tile_m=tile_m, sublane=sublane, fori_fn=_py_fori
            )
        )
        assert meta_ref.m_offset._arr[0] == 0

        lhs_pad = np.zeros((m_pad, k_dim), dtype=np.float32)
        lhs_pad[:m_orig] = lhs
        lhs_3d = lhs_pad.reshape(m_pad // sublane, sublane, k_dim)
        rhs_f32 = np.asarray(
            dequant_nvfp4_g16(jnp.asarray(w_q_st), jnp.asarray(w_s_st), layout="kn", out_dtype=jnp.float32)
        )
        out_3d = np.zeros((m_pad // sublane, sublane, n_dim), dtype=np.float32)
        for n_id in range(n_dim // tile_n):
            p_buf = np.zeros((sublane, tile_n), dtype=np.float32)
            for gm_id in range(num_gm):
                ms = int(meta_ref.m_offset._arr[gm_id])
                me = int(meta_ref.m_offset._arr[gm_id + 1])
                g_id = int(meta_ref.group_id._arr[gm_id])
                r0_l, span_l = nv_kernels._nvfp4_lhs_slice_bounds(ms, me, sublane)
                assert 0 <= r0_l and r0_l + span_l <= m_pad // sublane and 1 <= span_l <= num_sub_rows
                m_off = ms - (ms % sublane)
                m_s_loc, m_e_loc = ms - m_off, me - m_off
                assert 0 <= m_s_loc < m_e_loc <= tile_m
                acc = np.zeros((tile_m, tile_n), dtype=np.float32)
                for k_id in range(k_dim // tile_k):
                    l_tile = np.zeros((num_sub_rows, sublane, tile_k), dtype=np.float32)
                    l_tile[:span_l] = lhs_3d[r0_l : r0_l + span_l, :, k_id * tile_k : (k_id + 1) * tile_k]
                    r_tile = rhs_f32[g_id, k_id * tile_k : (k_id + 1) * tile_k, n_id * tile_n : (n_id + 1) * tile_n]
                    acc = acc + (l_tile.reshape(tile_m, tile_k) @ r_tile)
                rows = np.arange(tile_m, dtype=np.int32)[:, None]
                o_buf = np.where((m_s_loc <= rows) & (rows < m_e_loc), acc, 0.0).reshape(num_sub_rows, sublane, tile_n).copy()
                o_buf[0] += np.zeros((sublane, tile_n), dtype=np.float32) if gm_id == 0 else p_buf
                safe_sub = min(m_e_loc // sublane, num_sub_rows - 1)
                p_buf = np.zeros((sublane, tile_n), dtype=np.float32) if (m_e_loc % sublane) == 0 else o_buf[safe_sub].copy()
                r0_o, span_o = nv_kernels._nvfp4_out_slice_bounds(ms, me, sublane, gm_id == (num_gm - 1), jnp)
                r0_o_i, span_o_i = int(r0_o), int(span_o)
                assert 0 <= r0_o_i and r0_o_i + span_o_i <= m_pad // sublane
                if span_o_i > 0:
                    out_3d[r0_o_i : r0_o_i + span_o_i, :, n_id * tile_n : (n_id + 1) * tile_n] = o_buf[:span_o_i]
        valid = np.arange(m_orig, dtype=np.int32) < int(np.sum(gs_arr))
        sim_out = np.where(valid[:, None], out_3d.reshape(m_pad, n_dim)[:m_orig], 0.0)
        np.testing.assert_allclose(sim_out, ref_out, rtol=1e-4, atol=1e-4)

    # pack_nvfp4_to_tpu_rhs idempotency and invalid dtype guards
    w_nk, _, _, _ = _make_nvfp4_tensor(np.random.default_rng(314), (32, 64), scale_2_val=0.5)
    w_kn_u8 = pack_nvfp4_kn_u8_np(w_nk)
    p1 = pack_nvfp4_to_tpu_rhs(w_kn_u8, allow_native_fp4=True)
    p2 = pack_nvfp4_to_tpu_rhs(p1, allow_native_fp4=True)
    expected_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else jnp.uint8
    assert p1.dtype == expected_dt and p2.dtype == expected_dt
    np.testing.assert_array_equal(np.asarray(p1, dtype=np.float32), np.asarray(p2, dtype=np.float32))
    p_u8_1 = pack_nvfp4_to_tpu_rhs(w_kn_u8, allow_native_fp4=False)
    p_u8_2 = pack_nvfp4_to_tpu_rhs(p_u8_1, allow_native_fp4=False)
    assert p_u8_1.dtype == jnp.uint8 and p_u8_2.dtype == jnp.uint8
    np.testing.assert_array_equal(np.asarray(p_u8_1), np.asarray(p_u8_2))
    for bad_dt in (jnp.float32, jnp.int32):
        with pytest.raises(ValueError, match="expects uint8 or float4_e2m1fn"):
            pack_nvfp4_to_tpu_rhs(jnp.zeros((32, 32), dtype=bad_dt))

    class _FakeF4Dtype:
        pass

    fake_f4 = _FakeF4Dtype()
    fake_arr = type("_FakeF4Array", (), {"dtype": fake_f4, "shape": (64, 32)})()
    orig_asarray = jnp.asarray
    with (
        patch.object(jnp, "float4_e2m1fn", fake_f4, create=True),
        patch.object(
            jnp,
            "asarray",
            lambda x, dtype=None: x if type(x) is type(fake_arr) else orig_asarray(x, dtype=dtype),
        ),
    ):
        assert pack_nvfp4_to_tpu_rhs(fake_arr, allow_native_fp4=True) is fake_arr
        assert pack_nvfp4_to_tpu_rhs(fake_arr, allow_native_fp4=False) is fake_arr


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


def test_nvfp4_ep_moe_tpu_mocked_ragged_a2a_and_fallback() -> None:
    """Verify ``nvfp4_ep_moe_forward`` TPU-mocked ``ragged_a2a`` and allgather fallback branches."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.modules.moe import ep_moe
    from rtp_llm.tpu.worker.runtime import spmd_mesh as spmd

    rng = np.random.default_rng(20261203)
    mesh4 = Mesh(np.array(devs[:4]), axis_names=("ep",))
    t_glob, ep_h, ep_i, ep_e, topk = 8, 64, 32, 8, 2
    ew13_q, es13, ew2_q, es2, ew13_ref, ew2_ref = [], [], [], [], [], []
    for e in range(ep_e):
        gw, gs, gs2, _ = _make_nvfp4_tensor(rng, (ep_i, ep_h), scale_2_val=0.2 + 0.03 * e)
        uw, us, us2, _ = _make_nvfp4_tensor(rng, (ep_i, ep_h), scale_2_val=0.4)
        dw, ds, ds2, _ = _make_nvfp4_tensor(rng, (ep_h, ep_i), scale_2_val=0.3)
        q13, sc13 = concat_gate_up_nvfp4(gw, gs, gs2, uw, us, us2, to_bf16_u16=False)
        ew13_q.append(q13)
        es13.append(sc13)
        ew2_q.append(pack_nvfp4_kn_u8_np(dw))
        es2.append(fold_nvfp4_g16_scales_np(ds, ds2, to_bf16_u16=False))
        ew13_ref.append(
            np.concatenate(
                [dequant_nvfp4_g16_np(gw, gs, gs2).T, dequant_nvfp4_g16_np(uw, us, us2).T],
                axis=-1,
            )
        )
        ew2_ref.append(dequant_nvfp4_g16_np(dw, ds, ds2).T)

    x_bf16 = jnp.asarray(rng.normal(0.0, 0.4, (t_glob, ep_h)).astype(np.float32), dtype=jnp.bfloat16)
    x_np = np.asarray(x_bf16, dtype=np.float32)
    gate = rng.normal(0.0, 0.2, (ep_e, ep_h)).astype(np.float32)
    logits = x_np @ gate.T
    top_ids = np.argsort(-logits, axis=-1, kind="stable")[:, :topk].astype(np.int32)
    top_l = np.take_along_axis(logits, top_ids, axis=-1)
    top_e = np.exp(top_l - np.max(top_l, axis=-1, keepdims=True))
    top_w = (top_e / np.sum(top_e, axis=-1, keepdims=True)).astype(np.float32)
    routed_ref = np.zeros_like(x_np)
    for t_i in range(t_glob):
        for k_i in range(topk):
            eid = int(top_ids[t_i, k_i])
            gu = x_np[t_i] @ ew13_ref[eid]
            gp, up = gu[:ep_i], gu[ep_i:]
            routed_ref[t_i] += ((gp / (1.0 + np.exp(-gp))) * up @ ew2_ref[eid]) * top_w[t_i, k_i]

    sh_x = NamedSharding(mesh4, P("ep", None))
    sh_e = NamedSharding(mesh4, P("ep"))
    args = (
        jax.device_put(x_bf16, sh_x),
        jax.device_put(jnp.asarray(top_w, dtype=jnp.float32), sh_x),
        jax.device_put(jnp.asarray(top_ids, dtype=jnp.int32), sh_x),
        jax.device_put(jnp.asarray(np.stack(ew13_q)), sh_e),
        jax.device_put(jnp.asarray(np.stack(es13)), sh_e),
        jax.device_put(jnp.asarray(np.stack(ew2_q)), sh_e),
        jax.device_put(jnp.asarray(np.stack(es2)), sh_e),
    )
    specs = (P("ep", None), P("ep", None), P("ep", None), P("ep"), P("ep"), P("ep"), P("ep"))

    orig_sched = ep_moe.ragged_a2a_schedule
    sched_calls: list[int] = []

    def _spy_sched(*a: Any, **k: Any) -> Any:
        sched_calls.append(1)
        return orig_sched(*a, **k)

    def _call_nvfp4_ep(hx: Any, tw: Any, ti: Any, w13: Any, s13: Any, w2: Any, s2: Any) -> Any:
        return nvfp4_ep_moe_forward(hx, tw, ti, w13, s13, w2, s2, ep_axis="ep", ep_size=4, sharded_tokens=True)

    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", None, create=True),
        patch.object(ep_moe, "ragged_a2a_schedule", _spy_sched),
    ):
        got_fallback = spmd.shard_map_compat(
            jax, _call_nvfp4_ep, mesh=mesh4, in_specs=specs, out_specs=P("ep", None)
        )(*args)
    assert sched_calls == []
    assert rel_l2(np.asarray(got_fallback, dtype=np.float32), routed_ref) < 5e-3

    sched_calls.clear()
    r2a_calls: list[int] = []
    real_backend = str(jax.default_backend())
    r2a_impl = jax.lax.ragged_all_to_all if real_backend == "tpu" else _cpu_ragged_all_to_all_fn(jnp, jax.lax)

    def _spy_r2a(*a: Any, **k: Any) -> Any:
        r2a_calls.append(1)
        return r2a_impl(*a, **k)

    with (
        patch.object(jax, "default_backend", lambda: "tpu"),
        patch.object(jax.lax, "ragged_all_to_all", _spy_r2a, create=True),
        patch.object(ep_moe, "ragged_a2a_schedule", _spy_sched),
    ):
        got_r2a = spmd.shard_map_compat(
            jax, _call_nvfp4_ep, mesh=mesh4, in_specs=specs, out_specs=P("ep", None)
        )(*args)
    assert len(sched_calls) == 1
    assert len(r2a_calls) == 3
    assert rel_l2(np.asarray(got_r2a, dtype=np.float32), routed_ref) < 5e-3

    # t_loc=0 empty-token guard for both fallback and ragged_a2a paths
    empty_args = (
        jax.device_put(jnp.zeros((0, ep_h), dtype=jnp.bfloat16), sh_x),
        jax.device_put(jnp.zeros((0, topk), dtype=jnp.float32), sh_x),
        jax.device_put(jnp.zeros((0, topk), dtype=jnp.int32), sh_x),
        args[3], args[4], args[5], args[6],
    )
    fn_nv_empty = spmd.shard_map_compat(
        jax, _call_nvfp4_ep, mesh=mesh4, in_specs=specs, out_specs=P("ep", None)
    )
    with patch.object(jax, "default_backend", lambda: "tpu"), patch.object(jax.lax, "ragged_all_to_all", None, create=True):
        got_empty_fb = fn_nv_empty(*empty_args)
    with patch.object(jax, "default_backend", lambda: "tpu"), patch.object(jax.lax, "ragged_all_to_all", _spy_r2a, create=True):
        got_empty_r2a = fn_nv_empty(*empty_args)
    assert got_empty_fb.shape == (0, ep_h) and got_empty_fb.dtype == jnp.float32
    assert got_empty_r2a.shape == (0, ep_h) and got_empty_r2a.dtype == jnp.float32
