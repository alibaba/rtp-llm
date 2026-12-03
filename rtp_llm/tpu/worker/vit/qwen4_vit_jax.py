# -*- coding: utf-8 -*-
"""Pure JAX BF16 Vision Transformer forward & bucketed JIT compilation for Qwen4Exp."""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.worker.modules.base.norms import layer_norm
from rtp_llm.tpu.worker.modules.base.rope import apply_partial_rope
from rtp_llm.tpu.worker.runtime.runner_base import require_worker_jax
from rtp_llm.tpu.worker.vit.qwen4_vit_weights import Qwen4VitConfig, Qwen4VitWeights

__all__ = [
    "DEFAULT_VIT_BUCKETS",
    "Qwen4VitDeviceWeights",
    "Qwen4VitJaxExecutor",
    "bucket_for_patches",
    "fast_pos_embed_interpolate_np",
    "grid_positions_np",
    "rot_pos_emb_cos_sin_np",
    "segment_ids_np",
]

DEFAULT_VIT_BUCKETS: Tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)


def bucket_for_patches(n_patches: int, spatial_merge_unit: int = 4) -> int:
    """Choose smallest static padded token bucket >= ``max(4, n_patches)`` aligned to merge unit."""
    n = max(int(spatial_merge_unit), int(n_patches))
    for b in DEFAULT_VIT_BUCKETS:
        if b >= n and (b % spatial_merge_unit) == 0:
            return b
    align = max(128, int(spatial_merge_unit))
    return ((n + align - 1) // align) * align


def fast_pos_embed_interpolate_np(
    pos_embed_table: np.ndarray, grid_thw: np.ndarray, cfg: Qwen4VitConfig
) -> np.ndarray:
    """Bilinearly interpolate learned 2D position embeddings matching ``Qwen3_5MoeVisionModel``."""
    side = cfg.num_grid_per_side
    merge = cfg.spatial_merge_size
    grids = np.asarray(grid_thw, dtype=np.int64).reshape(-1, 3)
    idx_list = [[], [], [], []]
    w_list = [[], [], [], []]
    ts, hs, ws = [], [], []
    for t, h, w in grids.tolist():
        ts.append(int(t))
        hs.append(int(h))
        ws.append(int(w))
        h_idxs = np.linspace(0.0, float(side - 1), int(h), dtype=np.float32)
        w_idxs = np.linspace(0.0, float(side - 1), int(w), dtype=np.float32)
        h_f = np.floor(h_idxs).astype(np.int64)
        w_f = np.floor(w_idxs).astype(np.int64)
        h_c = np.clip(h_f + 1, 0, side - 1)
        w_c = np.clip(w_f + 1, 0, side - 1)
        dh = h_idxs - h_f.astype(np.float32)
        dw = w_idxs - w_f.astype(np.float32)
        bh_f = h_f[:, None] * side
        bh_c = h_c[:, None] * side
        idxs = (
            (bh_f + w_f[None, :]).reshape(-1),
            (bh_f + w_c[None, :]).reshape(-1),
            (bh_c + w_f[None, :]).reshape(-1),
            (bh_c + w_c[None, :]).reshape(-1),
        )
        ws_b = (
            ((1.0 - dh)[:, None] * (1.0 - dw)[None, :]).reshape(-1),
            ((1.0 - dh)[:, None] * dw[None, :]).reshape(-1),
            (dh[:, None] * (1.0 - dw)[None, :]).reshape(-1),
            (dh[:, None] * dw[None, :]).reshape(-1),
        )
        for k in range(4):
            idx_list[k].append(idxs[k])
            w_list[k].append(ws_b[k])

    if not ts:
        return np.zeros((0, cfg.hidden_size), dtype=np.float32)
    idx_arr = np.stack([np.concatenate(part, axis=0) for part in idx_list], axis=0)
    w_arr = np.stack([np.concatenate(part, axis=0) for part in w_list], axis=0).astype(np.float32)
    emb = (
        pos_embed_table[idx_arr[0]] * w_arr[0][:, None]
        + pos_embed_table[idx_arr[1]] * w_arr[1][:, None]
        + pos_embed_table[idx_arr[2]] * w_arr[2][:, None]
        + pos_embed_table[idx_arr[3]] * w_arr[3][:, None]
    )
    out_parts = []
    off = 0
    for t, h, w in zip(ts, hs, ws):
        n_hw = h * w
        chunk = emb[off : off + n_hw]
        off += n_hw
        rep = np.tile(chunk, (t, 1))
        perm = (
            rep.reshape(t, h // merge, merge, w // merge, merge, cfg.hidden_size)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(-1, cfg.hidden_size)
        )
        out_parts.append(perm)
    return np.ascontiguousarray(np.concatenate(out_parts, axis=0), dtype=np.float32)


def rot_pos_emb_cos_sin_np(
    grid_thw: np.ndarray, cfg: Qwen4VitConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2D vision rotary ``(cos, sin)`` of shape ``[N_patches, head_dim]``."""
    grids = np.asarray(grid_thw, dtype=np.int64).reshape(-1, 3)
    merge = cfg.spatial_merge_size
    rot_dim = cfg.head_dim // 2
    if grids.size == 0:
        return (
            np.zeros((0, cfg.head_dim), dtype=np.float32),
            np.zeros((0, cfg.head_dim), dtype=np.float32),
        )
    max_hw = max(max(int(h), int(w)) for _, h, w in grids.tolist())
    inv_freq = 1.0 / (
        float(cfg.rope_theta) ** (np.arange(0, rot_dim, 2, dtype=np.float32) / float(rot_dim))
    )
    freq_table = np.outer(np.arange(max_hw, dtype=np.float32), inv_freq)
    coord_parts = []
    for num_frames, height, width in grids.tolist():
        mh, mw = int(height) // merge, int(width) // merge
        br = np.arange(mh, dtype=np.int64)[:, None, None, None] * merge
        bc = np.arange(mw, dtype=np.int64)[None, :, None, None] * merge
        ir = np.arange(merge, dtype=np.int64)[None, None, :, None]
        ic = np.arange(merge, dtype=np.int64)[None, None, None, :]
        r_idx = np.broadcast_to(br + ir, (mh, mw, merge, merge)).reshape(-1)
        c_idx = np.broadcast_to(bc + ic, (mh, mw, merge, merge)).reshape(-1)
        coords = np.stack((r_idx, c_idx), axis=-1)
        if int(num_frames) > 1:
            coords = np.tile(coords, (int(num_frames), 1))
        coord_parts.append(coords)
    pos_ids = np.concatenate(coord_parts, axis=0)
    freqs = freq_table[pos_ids].reshape(pos_ids.shape[0], -1)
    emb = np.concatenate((freqs, freqs), axis=-1).astype(np.float32)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def segment_ids_np(grid_thw: np.ndarray) -> np.ndarray:
    """Assign per-frame packed segment IDs matching ``cu_seqlens``."""
    grids = np.asarray(grid_thw, dtype=np.int64).reshape(-1, 3)
    parts = []
    seg_idx = 0
    for t, h, w in grids.tolist():
        n_hw = int(h) * int(w)
        for _ in range(int(t)):
            parts.append(np.full((n_hw,), seg_idx, dtype=np.int32))
            seg_idx += 1
    if not parts:
        return np.zeros((0,), dtype=np.int32)
    return np.concatenate(parts, axis=0)


def grid_positions_np(grid_thw: np.ndarray, cfg: Qwen4VitConfig) -> np.ndarray:
    """Compute merged ``[N_merged, 3]`` ``(t, h, w)`` coordinates matching host mixin."""
    grids = np.asarray(grid_thw, dtype=np.int64).reshape(-1, 3)
    merge = cfg.spatial_merge_size
    parts = []
    for t, h, w in grids.tolist():
        mh, mw = int(h) // merge, int(w) // merge
        if t <= 0 or mh <= 0 or mw <= 0:
            continue
        tg = np.broadcast_to(np.arange(t, dtype=np.int32)[:, None, None], (t, mh, mw))
        hg = np.broadcast_to(np.arange(mh, dtype=np.int32)[None, :, None], (t, mh, mw))
        wg = np.broadcast_to(np.arange(mw, dtype=np.int32)[None, None, :], (t, mh, mw))
        parts.append(np.stack((tg.reshape(-1), hg.reshape(-1), wg.reshape(-1)), axis=1))
    if not parts:
        return np.zeros((0, 3), dtype=np.int32)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.int32)


def _linear_bias(jnp: Any, lax: Any, x: Any, weight: Any, bias: Any) -> Any:
    bf16 = jnp.bfloat16
    proj = lax.dot_general(
        x.astype(bf16), weight, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(bf16)
    return proj + bias[None, :]


class Qwen4VitDeviceWeights(NamedTuple):
    """Device-resident BF16 Qwen4Exp ViT PyTree passed into ``jax.jit``."""

    patch_proj_w: Any
    patch_proj_b: Any
    norm1_w: Any
    norm1_b: Any
    norm2_w: Any
    norm2_b: Any
    qkv_w: Any
    qkv_b: Any
    proj_w: Any
    proj_b: Any
    fc1_w: Any
    fc1_b: Any
    fc2_w: Any
    fc2_b: Any
    merger_norm_w: Any
    merger_norm_b: Any
    merger_fc1_w: Any
    merger_fc1_b: Any
    merger_fc2_w: Any
    merger_fc2_b: Any


class Qwen4VitJaxExecutor:
    """Device-resident BF16 Qwen4Exp ViT executor with bucketed ``jax.jit`` + ``lax.scan``."""

    def __init__(
        self, weights_u16: Qwen4VitWeights, cfg: Qwen4VitConfig, *, device_index: int = 0
    ) -> None:
        jax = require_worker_jax("Qwen4VitJaxExecutor", "qwen4_vit_jax")
        import jax.numpy as jnp

        lax = jax.lax
        self._jax = jax
        self._lax = lax
        self._jnp = jnp
        self.cfg = cfg
        devs = list(jax.local_devices()) or list(jax.devices())
        idx = int(device_index)
        if not 0 <= idx < len(devs):
            raise ValueError(
                f"Qwen4VitJaxExecutor device_index={idx} out of range for {len(devs)} JAX devices"
            )
        self._device_index = idx
        self._device = devs[idx]
        self._pos_embed_f32 = np.asarray(weights_u16.pos_embed_f32, dtype=np.float32)

        def _put_bf16(arr: Any) -> Any:
            u16 = jax.device_put(np.asarray(arr, dtype=np.uint16), self._device)
            return jax.device_put(lax.bitcast_convert_type(u16, jnp.bfloat16), self._device)

        with jax.default_device(self._device):
            self._dev_weights = Qwen4VitDeviceWeights(
                patch_proj_w=_put_bf16(weights_u16.patch_proj_w_u16),
                patch_proj_b=_put_bf16(weights_u16.patch_proj_b_u16),
                norm1_w=_put_bf16(weights_u16.norm1_w_u16),
                norm1_b=_put_bf16(weights_u16.norm1_b_u16),
                norm2_w=_put_bf16(weights_u16.norm2_w_u16),
                norm2_b=_put_bf16(weights_u16.norm2_b_u16),
                qkv_w=_put_bf16(weights_u16.qkv_w_u16),
                qkv_b=_put_bf16(weights_u16.qkv_b_u16),
                proj_w=_put_bf16(weights_u16.proj_w_u16),
                proj_b=_put_bf16(weights_u16.proj_b_u16),
                fc1_w=_put_bf16(weights_u16.fc1_w_u16),
                fc1_b=_put_bf16(weights_u16.fc1_b_u16),
                fc2_w=_put_bf16(weights_u16.fc2_w_u16),
                fc2_b=_put_bf16(weights_u16.fc2_b_u16),
                merger_norm_w=_put_bf16(weights_u16.merger_norm_w_u16),
                merger_norm_b=_put_bf16(weights_u16.merger_norm_b_u16),
                merger_fc1_w=_put_bf16(weights_u16.merger_fc1_w_u16),
                merger_fc1_b=_put_bf16(weights_u16.merger_fc1_b_u16),
                merger_fc2_w=_put_bf16(weights_u16.merger_fc2_w_u16),
                merger_fc2_b=_put_bf16(weights_u16.merger_fc2_b_u16),
            )
        self._jitted: Dict[int, Any] = {}

    def _compile_bucket(self, n_pad: int):
        fn = self._jitted.get(int(n_pad))
        if fn is not None:
            return fn
        jax, lax, jnp, cfg = self._jax, self._lax, self._jnp, self.cfg
        n_heads = int(cfg.num_heads)
        head_dim = int(cfg.head_dim)
        hidden = int(cfg.hidden_size)
        merge_u = int(cfg.spatial_merge_unit)
        eps = float(cfg.norm_eps)
        scale = float(head_dim ** -0.5)
        use_approx_gelu = cfg.hidden_act == "gelu_pytorch_tanh"

        def _forward_bucket(pixels, pos_emb, cos, sin, seg_id, w: Qwen4VitDeviceWeights):
            bf16 = jnp.bfloat16
            cos_f = cos.astype(jnp.float32)
            sin_f = sin.astype(jnp.float32)
            x = _linear_bias(jnp, lax, pixels, w.patch_proj_w, w.patch_proj_b) + pos_emb.astype(bf16)
            attn_mask = (seg_id[:, None] >= 0) & (seg_id[:, None] == seg_id[None, :])

            def _blk(h_in, layer_w):
                ln1_w, ln1_b, ln2_w, ln2_b, qw, qb, pw, pb, f1w, f1b, f2w, f2b = layer_w
                xn = layer_norm(h_in, ln1_w, ln1_b, eps, jnp=jnp, lax=lax)
                qkv = _linear_bias(jnp, lax, xn, qw, qb).reshape(n_pad, 3, n_heads, head_dim)
                q = apply_partial_rope(qkv[:, 0].astype(jnp.float32), cos_f, sin_f, jnp=jnp).astype(bf16)
                k = apply_partial_rope(qkv[:, 1].astype(jnp.float32), cos_f, sin_f, jnp=jnp).astype(bf16)
                v = qkv[:, 2]
                qh = q.swapaxes(0, 1)
                kh = k.swapaxes(0, 1)
                vh = v.swapaxes(0, 1)
                scores = lax.dot_general(
                    qh, kh, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32
                ) * jnp.float32(scale)
                scores = jnp.where(attn_mask[None, :, :], scores, jnp.float32(-1e9))
                probs = jax.nn.softmax(scores, axis=-1).astype(bf16)
                attn_out = (
                    lax.dot_general(probs, vh, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
                    .astype(bf16)
                    .swapaxes(0, 1)
                    .reshape(n_pad, hidden)
                )
                h_mid = h_in + _linear_bias(jnp, lax, attn_out, pw, pb)
                xm = layer_norm(h_mid, ln2_w, ln2_b, eps, jnp=jnp, lax=lax)
                mlp_a = jax.nn.gelu(_linear_bias(jnp, lax, xm, f1w, f1b), approximate=use_approx_gelu).astype(bf16)
                return h_mid + _linear_bias(jnp, lax, mlp_a, f2w, f2b), None

            scan_xs = (
                w.norm1_w,
                w.norm1_b,
                w.norm2_w,
                w.norm2_b,
                w.qkv_w,
                w.qkv_b,
                w.proj_w,
                w.proj_b,
                w.fc1_w,
                w.fc1_b,
                w.fc2_w,
                w.fc2_b,
            )
            h_final, _ = lax.scan(_blk, x, scan_xs)
            merged_in = layer_norm(
                h_final, w.merger_norm_w, w.merger_norm_b, eps, jnp=jnp, lax=lax
            ).reshape(n_pad // merge_u, hidden * merge_u)
            m_a = jax.nn.gelu(
                _linear_bias(jnp, lax, merged_in, w.merger_fc1_w, w.merger_fc1_b), approximate=False
            ).astype(bf16)
            return _linear_bias(jnp, lax, m_a, w.merger_fc2_w, w.merger_fc2_b)

        jitted = jax.jit(_forward_bucket)
        self._jitted[int(n_pad)] = jitted
        return jitted

    def forward(
        self, pixel_values: np.ndarray, grid_thw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run ViT on packed ``pixel_values`` and ``grid_thw``; return ``(features_f32, positions_i32)``."""
        grids = np.asarray(grid_thw, dtype=np.int32).reshape(-1, 3)
        pix = np.asarray(pixel_values, dtype=np.float32).reshape(-1, self.cfg.patch_input_dim)
        n_real = int(pix.shape[0])
        expect = int(np.sum(grids.prod(axis=1))) if grids.size else 0
        if n_real != expect:
            raise ValueError(f"pixel_values patches {n_real} != sum(grid_thw.prod(-1)) {expect}")
        positions = grid_positions_np(grids, self.cfg)
        if n_real == 0:
            return np.zeros((0, self.cfg.out_hidden_size), dtype=np.float32), positions

        pos_emb = fast_pos_embed_interpolate_np(self._pos_embed_f32, grids, self.cfg)
        cos, sin = rot_pos_emb_cos_sin_np(grids, self.cfg)
        seg_id = segment_ids_np(grids)

        merge_u = self.cfg.spatial_merge_unit
        n_pad = bucket_for_patches(n_real, merge_u)
        pad = n_pad - n_real
        if pad > 0:
            pix_p = np.pad(pix, ((0, pad), (0, 0)))
            pos_p = np.pad(pos_emb, ((0, pad), (0, 0)))
            cos_p = np.pad(cos, ((0, pad), (0, 0)))
            sin_p = np.pad(sin, ((0, pad), (0, 0)))
            seg_p = np.pad(seg_id, ((0, pad),), constant_values=-1)
        else:
            pix_p, pos_p, cos_p, sin_p, seg_p = pix, pos_emb, cos, sin, seg_id

        jax, jnp = self._jax, self._jnp
        with jax.default_device(self._device):
            fn = self._compile_bucket(n_pad)
            out_dev = fn(
                jax.device_put(np.asarray(pix_p, dtype=np.float32), self._device),
                jax.device_put(np.asarray(pos_p, dtype=np.float32), self._device),
                jax.device_put(np.asarray(cos_p, dtype=np.float32), self._device),
                jax.device_put(np.asarray(sin_p, dtype=np.float32), self._device),
                jax.device_put(np.asarray(seg_p, dtype=np.int32), self._device),
                self._dev_weights,
            )
        n_merged = n_real // merge_u
        feat_f32 = np.asarray(jax.device_get(out_dev[:n_merged].astype(jnp.float32)), dtype=np.float32)
        return feat_f32, positions

    def compiled_buckets(self) -> Sequence[int]:
        return tuple(sorted(self._jitted))
