# -*- coding: utf-8 -*-
"""Real-TPU7x device parity test for 3D interleaved mRoPE + YaRN and Qwen4VitRunner."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

import _qwen_test_ckpt as qck
from _test_helpers import decode_bf16_wire, require_tpu
from rtp_llm.tpu.protocol import (
    INPUT_VIT_GRID_THW,
    INPUT_VIT_PIXELS,
    OUTPUT_VIT_FEATURES,
    OUTPUT_VIT_POSITIONS,
)
from rtp_llm.tpu.worker.modules.base import multimodal as cmm
from rtp_llm.tpu.worker.modules.base import rope as rope_mod
from rtp_llm.tpu.worker.vit.qwen4_vit_jax import (
    fast_pos_embed_interpolate_np,
    rot_pos_emb_cos_sin_np,
)
from rtp_llm.tpu.worker.vit.qwen4_vit_runner import Qwen4VitRunner


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _np_vit_reference(raw_w: Dict[str, np.ndarray], pixels: np.ndarray, grid_thw: np.ndarray, cfg: Any) -> np.ndarray:
    x = (
        pixels @ raw_w["model.visual.patch_embed.proj.weight"].reshape(cfg.hidden_size, -1).T
        + raw_w["model.visual.patch_embed.proj.bias"]
    )
    x = x + fast_pos_embed_interpolate_np(raw_w["model.visual.pos_embed.weight"], grid_thw, cfg)
    cos, sin = rot_pos_emb_cos_sin_np(grid_thw, cfg)
    half = cfg.head_dim // 2
    cu = [0]
    for t, h, w in grid_thw.tolist():
        for _ in range(int(t)):
            cu.append(cu[-1] + int(h) * int(w))
    for i in range(cfg.depth):
        p = f"model.visual.blocks.{i}."
        xn = _np_layernorm(x, raw_w[p + "norm1.weight"], raw_w[p + "norm1.bias"], cfg.norm_eps)
        qkv = (xn @ raw_w[p + "attn.qkv.weight"].T + raw_w[p + "attn.qkv.bias"]).reshape(
            -1, 3, cfg.num_heads, cfg.head_dim
        )
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        ce, se_v = cos[:, None, :], sin[:, None, :]
        q = q * ce + np.concatenate((-q[..., half:], q[..., :half]), axis=-1) * se_v
        k = k * ce + np.concatenate((-k[..., half:], k[..., :half]), axis=-1) * se_v
        attn_parts = []
        for lo, hi in zip(cu[:-1], cu[1:]):
            qh, kh, vh = q[lo:hi].swapaxes(0, 1), k[lo:hi].swapaxes(0, 1), v[lo:hi].swapaxes(0, 1)
            sc = np.einsum("hqd,hkd->hqk", qh, kh) * (cfg.head_dim**-0.5)
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
            attn_parts.append(np.einsum("hqk,hkd->qhd", pr, vh).reshape(hi - lo, cfg.hidden_size))
        x = x + (np.concatenate(attn_parts, axis=0) @ raw_w[p + "attn.proj.weight"].T + raw_w[p + "attn.proj.bias"])
        xm = _np_layernorm(x, raw_w[p + "norm2.weight"], raw_w[p + "norm2.bias"], cfg.norm_eps)
        mh = xm @ raw_w[p + "mlp.linear_fc1.weight"].T + raw_w[p + "mlp.linear_fc1.bias"]
        ma = 0.5 * mh * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (mh + 0.044715 * (mh**3))))
        x = x + (ma @ raw_w[p + "mlp.linear_fc2.weight"].T + raw_w[p + "mlp.linear_fc2.bias"])
    m = _np_layernorm(x, raw_w["model.visual.merger.norm.weight"], raw_w["model.visual.merger.norm.bias"], cfg.norm_eps)
    m = m.reshape(-1, cfg.hidden_size * cfg.spatial_merge_unit)
    mh = m @ raw_w["model.visual.merger.linear_fc1.weight"].T + raw_w["model.visual.merger.linear_fc1.bias"]
    ma = mh * 0.5 * (1.0 + np.vectorize(math.erf)(mh / np.sqrt(2.0)))
    return ma @ raw_w["model.visual.merger.linear_fc2.weight"].T + raw_w["model.visual.merger.linear_fc2.bias"]


def test_tpu7x_3d_mrope_yarn_and_qwen4_vit_runner() -> None:
    """Verify 3D interleaved mRoPE + 1M YaRN and Qwen4VitRunner bucketed forward parity on TPU7x."""
    jax, jnp, _ = require_tpu(1)
    rp = {**qck.YARN_1M_RP, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}
    pos_3d_np = np.array(
        [
            [0, 1, 1, 500000, 1048575],
            [0, 1, 2, 500003, 1048575],
            [0, 2, 1, 500007, 1048575],
        ],
        dtype=np.int32,
    )
    cos_ref, sin_ref = cmm.mrope_cos_sin_jax(pos_3d_np, 64, [11, 11, 10], 1e7, np, is_3d=True, rope_parameters=rp)
    cos_tpu, sin_tpu = jax.jit(
        lambda p: cmm.mrope_cos_sin_jax(p, 64, [11, 11, 10], 1e7, jnp, is_3d=True, rope_parameters=rp)
    )(jnp.asarray(pos_3d_np))
    np.testing.assert_allclose(np.asarray(jax.device_get(cos_tpu)), cos_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(jax.device_get(sin_tpu)), sin_ref, atol=1e-4, rtol=1e-4)

    x_np = np.random.default_rng(707).normal(0.0, 0.5, size=(5, 4, 128)).astype(np.float32)
    rot_tpu = np.asarray(
        jax.device_get(
            jax.jit(lambda x, c, s: rope_mod.apply_partial_rope(x, c, s, jnp=jnp))(
                jnp.asarray(x_np, jnp.bfloat16), cos_tpu, sin_tpu
            )
        )
    )
    assert rot_tpu.shape == x_np.shape and np.all(np.isfinite(rot_tpu))

    cfg, vc_dict, raw = qck.make_qwen4_vit_fixture(seed=202612)
    runner = Qwen4VitRunner({"vision_config": vc_dict, "vit_weights": raw, "device_index": 0})
    runner.init()
    rng = np.random.default_rng(202612)
    for grid_list in ([[1, 4, 4], [1, 2, 4]], [[1, 4, 4]]):
        grid_thw = np.array(grid_list, dtype=np.int32)
        n_patches = int(np.sum(grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]))
        pixels = rng.normal(0.0, 0.5, size=(n_patches, cfg.patch_input_dim)).astype(np.float32)
        resp = runner.forward({INPUT_VIT_PIXELS: pixels, INPUT_VIT_GRID_THW: grid_thw.tolist()})
        feats = decode_bf16_wire(resp[OUTPUT_VIT_FEATURES])
        ref = _np_vit_reference(raw, pixels, grid_thw, cfg)
        assert feats.shape == ref.shape
        np.testing.assert_allclose(feats, ref, atol=3e-2, rtol=3e-2)
        assert len(resp[OUTPUT_VIT_POSITIONS]) == ref.shape[0]
    assert runner.state()["buckets_compiled"] == [128]
