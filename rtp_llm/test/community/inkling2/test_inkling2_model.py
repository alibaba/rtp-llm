"""Synthetic unit & integration tests for unified Inkling2Model (Small & Mini).

Covers:
- Linear Small-style (48P->48L architecture, mixed NVFP4 + MXFP8) prefill & decode parity.
- Looped Mini-style (24P->48L 3-pass architecture, cross-pass MessageGate) full prefill,
  chunked prefill, prefix cache hit, decode, and multi-token target verify parity.
- Multimodal embedding scatter strictly AFTER ``embed_norm``.
- Auxiliary hidden state capture (``mtp_target_hidden_states``) & ``forward_post_layers``
  softcap + unpadded vocab masking at TP=1 and TP=8.
- CUDA Graph capture + 10-replay bit-exactness with live-mutated metadata & padding rows.
- Small-style TP=8, EP=8 weight-sharding and module geometry validation.
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.desc import (
    Inkling2,
    Inkling2Loop,
    get_inkling2_config,
    get_inkling2_logical_schedule,
)
from rtp_llm.models.inkling2.kv_cache import (
    FULL_KV_TAG,
    SCONV_STATE_TAG,
    SWA_KV_TAG,
    resolve_local_kv_heads,
    sconv_state_entry_elems,
)
from rtp_llm.models.inkling2.weight import INKLING2_W
from rtp_llm.models_py.model_desc.inkling2 import (
    Inkling2GraphOwner,
    Inkling2Model,
    Inkling2MtpModel,
)
from rtp_llm.models_py.modules.inkling2.moe import (
    dequantize_inkling2_mxfp8,
    dequantize_inkling2_nvfp4,
    inkling2_situ_reference,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import (
    LayerKVCache,
    PyAttentionInputs,
    PyModelInputs,
    PyMultimodalInputs,
)
from rtp_llm.utils.model_weight import W


class _MockTaggedKVCache:
    """Minimal multi-tag KV + sconv_state cache pool matching engine LayerKVCache API."""

    def __init__(
        self,
        *,
        num_logical_layers: int,
        local_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        local_layer_ids: set[int],
        physical_idx_by_logical: List[int],
        state_tail_pad: int = 0,
    ) -> None:
        self.layer_count = num_logical_layers
        self.group_tags = [SWA_KV_TAG, FULL_KV_TAG, SCONV_STATE_TAG]
        self._block_size = block_size
        self._layers: Dict[Tuple[int, str], LayerKVCache] = {}

        sconv_entry = sconv_state_entry_elems(local_kv_heads, head_dim, hidden_size)
        sconv_width = 3 * sconv_entry + state_tail_pad

        for l_idx in range(num_logical_layers):
            p_idx = physical_idx_by_logical[l_idx]
            kv_tag = SWA_KV_TAG if p_idx in local_layer_ids else FULL_KV_TAG
            kv_buf = torch.zeros(
                (num_blocks, 2, local_kv_heads, block_size, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            self._layers[(l_idx, kv_tag)] = LayerKVCache(
                kv_buf, block_size, l_idx, kv_tag
            )

            sc_buf = torch.zeros(
                (num_blocks, sconv_width),
                dtype=torch.bfloat16,
                device=device,
            )
            self._layers[(l_idx, SCONV_STATE_TAG)] = LayerKVCache(
                sc_buf, block_size, l_idx, SCONV_STATE_TAG
            )

    def get_layer_cache(self, layer_id: int, tag: str = "") -> LayerKVCache:
        return self._layers[(layer_id, tag)]

    def get_layer_cache_groups(self, layer_id: int) -> List[LayerKVCache]:
        return [v for (lid, _tag), v in self._layers.items() if lid == layer_id]

    def clone_buffers(self) -> Dict[Tuple[int, str], torch.Tensor]:
        return {k: v.kv_cache_base.clone() for k, v in self._layers.items()}

    def restore_buffers(self, snap: Dict[Tuple[int, str], torch.Tensor]) -> None:
        for k, buf in snap.items():
            self._layers[k].kv_cache_base.copy_(buf)


def _pack_synthetic_nvfp4(
    w_f32: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[E, N, K]`` FP32 weights into valid NVFP4 uint8 + e4m3 scales + amax."""
    e, n, k = w_f32.shape
    device = w_f32.device
    denom = torch.tensor([2688.0], dtype=torch.float32, device=device)
    w_blocks = w_f32.view(e, n, k // 16, 16)
    blk_absmax = w_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    amax = blk_absmax.amax(dim=(1, 2, 3)).clamp(min=1e-6).contiguous()  # [E]
    global_scale = denom / amax  # [E], note (blk_absmax/6)*(denom/amax) <= 448
    blk_scale_f32 = (blk_absmax.squeeze(-1) / 6.0) * global_scale.view(e, 1, 1)
    scale_e4m3 = blk_scale_f32.clamp(max=448.0).to(torch.float8_e4m3fn)

    fp4_pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    real_scale = (
        (scale_e4m3.float() * (amax.view(e, 1, 1) / denom))
        .unsqueeze(-1)
        .clamp(min=1e-12)
    )
    norm_w = (w_blocks / real_scale).clamp(-6.0, 6.0)
    signs = (norm_w < 0).to(torch.uint8) << 3
    mags = torch.argmin((norm_w.abs().unsqueeze(-1) - fp4_pos).abs(), dim=-1).to(
        torch.uint8
    )
    codes = (signs | mags).view(e, n, k // 2, 2)
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return packed.contiguous(), scale_e4m3.contiguous(), amax, denom


def _pack_synthetic_mxfp8(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[E, N, K]`` FP32 weights into MXFP8 e4m3 + uint8 UE8M0 scales."""
    e, n, k = w_f32.shape
    w_blocks = w_f32.view(e, n, k // 32, 32)
    max_val = w_blocks.abs().amax(dim=-1).clamp(min=1e-6)
    exp = torch.ceil(torch.log2(max_val / 224.0)).clamp(-20, 20).to(torch.int32)
    ue8m0 = (exp + 127).clamp(1, 254).to(torch.uint8)
    scale_f32 = torch.pow(2.0, (ue8m0.to(torch.float32) - 127.0)).unsqueeze(-1)
    q_f8 = (w_blocks / scale_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q_f8.view(e, n, k).contiguous(), ue8m0.contiguous()


def _make_inkling2_test_config(
    *,
    is_loop: bool,
    hidden_size: int = 256,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    n_routed_experts: int = 8,
    top_k: int = 2,
    vocab_size: int = 512,
    unpadded_vocab_size: int = 500,
    num_physical_layers: int = 12,
    local_layer_ids: Optional[List[int]] = None,
    mxfp8_layers: Optional[List[int]] = None,
    capture_aux_layer_ids: Optional[List[int]] = None,
    sliding_window_size: int = 64,
    rel_extent: int = 128,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
) -> Tuple[ModelConfig, ParallelismConfig, Dict[str, Any]]:
    n_blocks_phys = num_physical_layers
    if local_layer_ids is None:
        local_layer_ids = [i for i in range(n_blocks_phys) if (i % 6) != 5]
    if mxfp8_layers is None:
        mxfp8_layers = []

    if is_loop:
        # 18P -> 30L (pre 0..5, loop 6..11 x 3 passes, post 12..17)
        core_start = 6
        core_end = 12
        num_passes = 3
        loop_cfg = {
            "core_start": core_start,
            "core_end": core_end,
            "num_passes": num_passes,
            "gate_rank": 16,
            "is_varloop": False,
        }
    else:
        loop_cfg = None

    raw_cfg: Dict[str, Any] = {
        "model_type": "inkling2_loop" if is_loop else "inkling2",
        "text_config": {
            "model_type": "inkling2_loop_text" if is_loop else "inkling2_text",
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": n_blocks_phys,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "swa_num_attention_heads": num_heads,
            "swa_num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "swa_head_dim": head_dim,
            "d_rel": 16,
            "rel_extent": rel_extent,
            "sliding_window_size": sliding_window_size,
            "sconv_kernel_size": 4,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "rms_norm_eps": 1e-6,
            "use_value_norm_no_gamma": True,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "n_routed_experts": n_routed_experts,
            "num_experts_per_tok": top_k,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
            "vocab_size": vocab_size,
            "unpadded_vocab_size": unpadded_vocab_size,
            "final_logit_softcapping": 30.0,
            "q_bias": False,
            "o_bias": False,
            "local_layer_ids": local_layer_ids,
            "mxfp8_layers": mxfp8_layers,
            "nvfp4_layers": [
                i for i in range(n_blocks_phys) if i not in set(mxfp8_layers)
            ],
            "loop_config": loop_cfg,
        },
    }
    cls = Inkling2Loop if is_loop else Inkling2
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(f"{tmpdir}/config.json", "w") as f:
            json.dump(raw_cfg, f)
        nvfp4_ids = [i for i in range(n_blocks_phys) if i not in set(mxfp8_layers)]
        hf_quant = {
            "quant_method": "inkling2",
            "model": {
                "parameter_groups": [
                    {
                        "compute_dtype": "nvfp4",
                        "weight_transform": "nvfp4_nearest",
                        "tensors": [
                            f"model.llm.layers.{i}.mlp.experts.w13_weight"
                            for i in nvfp4_ids
                        ],
                    },
                    {
                        "compute_dtype": "mxfp8",
                        "weight_transform": "mxfp8_nearest",
                        "tensors": [
                            f"model.llm.layers.{i}.mlp.experts.w13_weight"
                            for i in mxfp8_layers
                        ],
                    },
                ]
            },
        }
        with open(f"{tmpdir}/hf_quant_config.json", "w") as f:
            json.dump(hf_quant, f)
        mc = cls._create_config(tmpdir)
    mc.attn_config.tokens_per_block = 16
    if capture_aux_layer_ids:
        mc.capture_aux_hidden_layer_ids = list(capture_aux_layer_ids)

    pc = ParallelismConfig()
    pc.tp_size = tp_size
    pc.tp_rank = tp_rank
    pc.ep_size = ep_size
    pc.ep_rank = ep_rank
    return mc, pc, get_inkling2_config(mc)


def _build_synthetic_weights(
    mc: ModelConfig,
    pc: ParallelismConfig,
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    seed: int = 42,
) -> ModelWeights:
    """Create valid synthetic ``ModelWeights`` on ``device`` matching ``INKLING2_W``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    randn = lambda shape, std=0.05, dtype=torch.bfloat16: (
        torch.randn(shape, generator=g, dtype=torch.float32) * std
    ).to(device=device, dtype=dtype)
    H, E, I = int(mc.hidden_size), int(mc.expert_num), int(mc.moe_inter_size)
    tp_size, ep_size = int(pc.get_attn_tp_size()), int(pc.ep_size)
    e_local, n_phys, n_log = (
        E // ep_size,
        int(cfg["num_physical_layers"]),
        int(cfg["num_logical_layers"]),
    )
    local_set, mxfp8_set, is_loop = (
        set(int(i) for i in cfg["local_layer_ids"]),
        set(int(i) for i in (cfg["mxfp8_layers"] if "mxfp8_layers" in cfg else [])),
        cfg["loop_config"] is not None,
    )
    mw = ModelWeights(n_log, str(device), torch.bfloat16)
    mw.global_weights[W.embedding] = randn((mc.vocab_size, H // tp_size), std=0.2)
    mw.global_weights[INKLING2_W.embed_norm_weight] = torch.ones(
        H, dtype=torch.bfloat16, device=device
    )
    mw.global_weights[W.final_ln_gamma] = torch.ones(
        H, dtype=torch.bfloat16, device=device
    )
    mw.global_weights[W.lm_head] = randn((mc.vocab_size // tp_size, H), std=0.1)
    mw.global_weights[INKLING2_W.attn_res_output_query] = randn(
        (H,), std=0.1, dtype=torch.float32
    )

    if is_loop:
        core_start = int(cfg["loop_config"]["core_start"])
        core_end = int(cfg["loop_config"]["core_end"])
        gate_rank = int(cfg["loop_config"]["gate_rank"])
        num_core = core_end - core_start
        mw.global_weights[INKLING2_W.loop_cross_pass_queries] = randn(
            (num_core, 4, H), std=0.1, dtype=torch.float32
        )

    for p in range(n_phys):
        is_loc = p in local_set
        is_mxfp8 = p in mxfp8_set
        hq = (
            int(cfg["swa_num_attention_heads"] if is_loc else mc.attn_config.head_num)
            // tp_size
        )
        hkv = resolve_local_kv_heads(
            int(
                cfg["swa_num_key_value_heads"] if is_loc else mc.attn_config.kv_head_num
            ),
            tp_size,
        )
        hd = int(cfg["swa_head_dim"] if is_loc else mc.attn_config.size_per_head)
        d_rel = int(cfg["d_rel"])
        rel_ext = (
            min(int(cfg["rel_extent"]), int(cfg["sliding_window_size"]))
            if is_loc
            else int(cfg["rel_extent"])
        )
        q_dim = hq * hd
        kv_dim = hkv * hd
        r_dim = hq * d_rel

        lw: Dict[str, torch.Tensor] = {}
        if p >= 1:
            q_shape = (H,) if is_loc else (3, H)
            lw[INKLING2_W.attn_res_attn_query] = randn(
                q_shape, std=0.1, dtype=torch.float32
            )
        lw[INKLING2_W.attn_res_mlp_query] = randn((H,), std=0.1, dtype=torch.float32)

        if is_loc:
            lw[INKLING2_W.attn_norm_weight] = torch.ones(
                H, dtype=torch.bfloat16, device=device
            )
        else:
            lw[INKLING2_W.q_input_norm_weight] = torch.ones(
                H, dtype=torch.bfloat16, device=device
            )
            lw[INKLING2_W.k_input_norm_weight] = torch.ones(
                H, dtype=torch.bfloat16, device=device
            )
            lw[INKLING2_W.v_input_norm_weight] = torch.ones(
                H, dtype=torch.bfloat16, device=device
            )
        lw[INKLING2_W.mlp_norm_weight] = torch.ones(
            H, dtype=torch.bfloat16, device=device
        )

        lw[INKLING2_W.attn_wq_du] = randn((q_dim, H))
        lw[INKLING2_W.attn_wk_dv] = randn((kv_dim, H))
        lw[INKLING2_W.attn_wv_dv] = randn((kv_dim, H))
        lw[INKLING2_W.attn_wr_du] = randn((r_dim, H))
        lw[INKLING2_W.attn_gate_attn] = randn((q_dim, H))
        lw[INKLING2_W.attn_sink_proj] = randn((hq, H))
        lw[INKLING2_W.attn_wo_ud] = randn((H, q_dim))
        lw[INKLING2_W.attn_q_l2_clip_scale] = torch.ones(
            (hq, hd), dtype=torch.bfloat16, device=device
        )
        lw[INKLING2_W.attn_rel_l2_clip_scale] = torch.ones(
            (hq, d_rel), dtype=torch.bfloat16, device=device
        )
        lw[INKLING2_W.attn_rel_logits_proj] = randn((d_rel, rel_ext), std=0.05)

        if is_loc:
            lw[INKLING2_W.k_sconv_weight] = randn((kv_dim, 1, 4), std=0.25)
            lw[INKLING2_W.v_sconv_weight] = randn((kv_dim, 1, 4), std=0.25)
        else:
            lw[INKLING2_W.k_sconv_static_w] = randn((4, kv_dim), std=0.25)
            lw[INKLING2_W.k_sconv_weight_proj] = randn((hkv * 4, H), std=0.1)
            lw[INKLING2_W.v_sconv_static_w] = randn((4, kv_dim), std=0.25)
            lw[INKLING2_W.v_sconv_weight_proj] = randn((hkv * 4, H), std=0.1)
        lw[INKLING2_W.attn_sconv_weight] = randn((H, 1, 4), std=0.25)
        lw[INKLING2_W.mlp_sconv_weight] = randn((H, 1, 4), std=0.25)

        if is_loop and (core_start <= p < core_end):
            for cname in INKLING2_W.CONTROLLER_NAMES:
                lw[INKLING2_W.controller_key(cname, "down_weight")] = randn(
                    (gate_rank, 2 * H), std=0.08
                )
                lw[INKLING2_W.controller_key(cname, "forget_weight")] = randn(
                    (H, gate_rank), std=0.08
                )
                lw[INKLING2_W.controller_key(cname, "gain_weight")] = randn(
                    (H, gate_rank), std=0.08
                )

        lw[INKLING2_W.moe_gate_weight] = randn((E, H), std=0.1)
        lw[INKLING2_W.moe_gate_bias] = torch.linspace(
            -4.0, 4.0, E, dtype=torch.float32, device=device
        )

        w13_f32 = randn((e_local, 2 * I, H), std=0.03, dtype=torch.float32)
        w2_f32 = randn((e_local, H, I), std=0.03, dtype=torch.float32)
        if is_mxfp8:
            w13_q, w13_s = _pack_synthetic_mxfp8(w13_f32)
            w2_q, w2_s = _pack_synthetic_mxfp8(w2_f32)
            lw[INKLING2_W.moe_w13_weight] = w13_q
            lw[INKLING2_W.moe_w13_scale] = w13_s
            lw[INKLING2_W.moe_w2_weight] = w2_q
            lw[INKLING2_W.moe_w2_scale] = w2_s
        else:
            w13_q, w13_s, w13_amax, denom = _pack_synthetic_nvfp4(w13_f32)
            w2_q, w2_s, w2_amax, denom2 = _pack_synthetic_nvfp4(w2_f32)
            lw[INKLING2_W.moe_w13_weight] = w13_q
            lw[INKLING2_W.moe_w13_scale] = w13_s
            lw[INKLING2_W.moe_w13_amax] = w13_amax
            lw[INKLING2_W.moe_w13_denom] = denom
            lw[INKLING2_W.moe_w2_weight] = w2_q
            lw[INKLING2_W.moe_w2_scale] = w2_s
            lw[INKLING2_W.moe_w2_amax] = w2_amax
            lw[INKLING2_W.moe_w2_denom] = denom2

        mw.weights[p] = lw
    return mw


# ---------------------------------------------------------------------------
# Pure PyTorch Reference Oracle (matching HF Inkling2 / Inkling2Loop math)
# ---------------------------------------------------------------------------


def _ref_rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float()
    return normed.to(x.dtype if weight is None else weight.dtype)


def _ref_block_attn_res(
    blocks: List[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    stacked = torch.stack(blocks + [partial], dim=0).float()  # [M, T, H]
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    q = query.float() / math.sqrt(float(query.shape[-1]))
    if q.ndim == 1:
        logits = (
            normed * q[:, None, :] if False else torch.einsum("mth,h->mt", normed, q)
        )
        w = torch.softmax(logits, dim=0)
        return (w.unsqueeze(-1) * normed).sum(dim=0)  # [T, H] FP32
    logits = torch.einsum("mth,qh->qmt", normed, q)
    w = torch.softmax(logits, dim=1)
    return torch.einsum("qmt,mth->qth", w, normed)  # [Q, T, H] FP32


def _ref_message_gate(
    h: torch.Tensor,
    m: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    hf = _ref_rms_norm(h.float(), eps=eps).to(down_w.dtype)
    mf = _ref_rms_norm(m.float(), eps=eps).to(down_w.dtype)
    z = F.linear(torch.cat([hf, mf], dim=-1), down_w).float()
    f = torch.tanh(F.linear(z, forget_w.float()))
    g = torch.tanh(F.linear(z, gain_w.float()))
    mixed = (1.0 - f) * h.float() + g * m.float()
    return _ref_rms_norm(mixed, norm_w, eps=eps)


def _ref_static_sconv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # x: [T, D] for a single sequence; Inkling2 conv includes identity residual (+ x_t)
    T, D = x.shape
    wf = w.squeeze(1).float()  # [D, 4], index 3 is lag 0
    xf = x.float()
    pad = torch.zeros((3, D), dtype=torch.float32, device=x.device)
    xp = torch.cat([pad, xf], dim=0)  # [T+3, D]
    acc = xf.clone()
    for lag in range(4):
        acc = acc + xp[3 - lag : 3 - lag + T] * wf[:, 3 - lag]
    return (acc / math.sqrt(5.0)).to(x.dtype)


def _ref_dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w: torch.Tensor,
    weight_proj: torch.Tensor,
    n_kv_heads: int,
) -> torch.Tensor:
    T, D = x.shape
    hd = D // n_kv_heads
    sw = static_w.float()  # [4, D], index 0 is lag 0
    dw = (
        F.linear(dyn_in.to(weight_proj.dtype), weight_proj)
        .float()
        .view(T, n_kv_heads, 4)
    )
    dw = dw.repeat_interleave(hd, dim=1).reshape(T, D, 4)
    xf = x.float()
    pad = torch.zeros((3, D), dtype=torch.float32, device=x.device)
    xp = torch.cat([pad, xf], dim=0)
    acc = xf.clone()
    for lag in range(4):
        acc = acc + xp[3 - lag : 3 - lag + T] * (sw[lag].unsqueeze(0) + dw[:, :, lag])
    return (acc / 3.0).to(x.dtype)


def _ref_inkling2_moe(
    x: torch.Tensor,
    lw: Dict[str, torch.Tensor],
    is_mxfp8: bool,
    top_k: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    logits = F.linear(x.float(), lw[INKLING2_W.moe_gate_weight].float())
    scores = torch.sigmoid(logits)
    sel_logits = scores + lw[INKLING2_W.moe_gate_bias].float().unsqueeze(0)
    _, topk_idx = torch.topk(sel_logits, k=top_k, dim=-1, sorted=False)
    raw_w = torch.gather(scores, 1, topk_idx)
    topk_w = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * route_scale
    if is_mxfp8:
        w13 = dequantize_inkling2_mxfp8(
            lw[INKLING2_W.moe_w13_weight], lw[INKLING2_W.moe_w13_scale]
        ).float()
        w2 = dequantize_inkling2_mxfp8(
            lw[INKLING2_W.moe_w2_weight], lw[INKLING2_W.moe_w2_scale]
        ).float()
    else:
        w13 = dequantize_inkling2_nvfp4(
            lw[INKLING2_W.moe_w13_weight],
            lw[INKLING2_W.moe_w13_scale],
            lw[INKLING2_W.moe_w13_amax],
            lw[INKLING2_W.moe_w13_denom],
        ).float()
        w2 = dequantize_inkling2_nvfp4(
            lw[INKLING2_W.moe_w2_weight],
            lw[INKLING2_W.moe_w2_scale],
            lw[INKLING2_W.moe_w2_amax],
            lw[INKLING2_W.moe_w2_denom],
        ).float()

    out = torch.zeros_like(x, dtype=torch.float32)
    xf = x.float()
    for t in range(x.shape[0]):
        for ki in range(top_k):
            e = int(topk_idx[t, ki].item())
            gu = F.linear(xf[t : t + 1], w13[e])
            act = inkling2_situ_reference(gu, gate_softcap=gate_cap, up_softcap=up_cap)
            down = F.linear(act, w2[e])
            out[t : t + 1] += topk_w[t, ki] * down
    return out.to(x.dtype)


def _ref_single_seq_forward(
    input_ids: torch.Tensor,
    mc: ModelConfig,
    cfg: Dict[str, Any],
    mw: ModelWeights,
    *,
    mm_override: Optional[Tuple[List[torch.Tensor], List[int]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
    """Pure PyTorch single-sequence reference forward returning ``(final_hidden, logits, partial_before)``."""
    sched = get_inkling2_logical_schedule(mc)
    g = mw.global_weights
    is_loop = cfg["loop_config"] is not None
    core_start = int(cfg["loop_config"]["core_start"]) if is_loop else -1
    local_set, mxfp8_set = set(int(i) for i in cfg["local_layer_ids"]), set(
        int(i) for i in (cfg["mxfp8_layers"] if "mxfp8_layers" in cfg else [])
    )
    T = int(input_ids.shape[0])

    emb = F.embedding(input_ids.long(), g[W.embedding].to(input_ids.device))
    hidden = _ref_rms_norm(emb, g[INKLING2_W.embed_norm_weight], eps=1e-6)
    if mm_override is not None:
        feats, locs = mm_override
        for feat, loc in zip(feats, locs):
            hidden[loc : loc + feat.shape[0]] = feat.to(hidden.dtype)

    blocks: List[torch.Tensor] = []
    partial = hidden.float()
    snap_blocks_len = 0
    snap_partial: Optional[torch.Tensor] = None
    prev_blocks: List[torch.Tensor] = []
    partial_before: Dict[int, torch.Tensor] = {}

    for step in sched:
        if is_loop:
            if step.physical_idx == core_start and step.pass_idx == 0:
                snap_blocks_len = len(blocks)
                snap_partial = partial.clone()
            elif step.pass_idx > 0 and step.loop_layer_idx == 0:
                prev_blocks = [b.clone() for b in blocks[snap_blocks_len + 1 :]] + [
                    partial.clone()
                ]
                blocks = blocks[:snap_blocks_len]
                assert snap_partial is not None
                partial = snap_partial.clone()

        partial_before[step.logical_idx] = partial.to(torch.bfloat16).clone()

        lw = mw.weights[step.physical_idx]
        p = step.physical_idx
        is_loc = p in local_set
        hq = int(cfg["swa_num_attention_heads"] if is_loc else mc.attn_config.head_num)
        hkv = int(
            cfg["swa_num_key_value_heads"] if is_loc else mc.attn_config.kv_head_num
        )
        hd = int(cfg["swa_head_dim"] if is_loc else mc.attn_config.size_per_head)
        d_rel = int(cfg["d_rel"])
        rel_ext = (
            min(int(cfg["rel_extent"]), int(cfg["sliding_window_size"]))
            if is_loc
            else int(cfg["rel_extent"])
        )

        msgs = None
        if is_loop and step.pass_idx > 0:
            assert step.loop_layer_idx is not None
            msgs = _ref_block_attn_res(
                prev_blocks[:-1],
                prev_blocks[-1],
                g[INKLING2_W.loop_cross_pass_queries][step.loop_layer_idx],
            )

        if p == 0:
            qh = _ref_rms_norm(
                partial.to(torch.bfloat16), lw[INKLING2_W.attn_norm_weight]
            )
            kh, vh = qh, qh
        elif is_loc:
            h_in = _ref_block_attn_res(
                blocks, partial, lw[INKLING2_W.attn_res_attn_query]
            )
            if msgs is None:
                qh = _ref_rms_norm(
                    h_in.to(torch.float32), lw[INKLING2_W.attn_norm_weight]
                ).to(torch.bfloat16)
                kh, vh = qh, qh
            else:
                qh = _ref_message_gate(
                    h_in,
                    msgs[0],
                    lw[INKLING2_W.controller_key("attn", "down_weight")],
                    lw[INKLING2_W.controller_key("attn", "forget_weight")],
                    lw[INKLING2_W.controller_key("attn", "gain_weight")],
                    lw[INKLING2_W.attn_norm_weight],
                )
                kh = _ref_message_gate(
                    h_in,
                    msgs[1],
                    lw[INKLING2_W.controller_key("k", "down_weight")],
                    lw[INKLING2_W.controller_key("k", "forget_weight")],
                    lw[INKLING2_W.controller_key("k", "gain_weight")],
                    lw[INKLING2_W.attn_norm_weight],
                )
                vh = _ref_message_gate(
                    h_in,
                    msgs[2],
                    lw[INKLING2_W.controller_key("v", "down_weight")],
                    lw[INKLING2_W.controller_key("v", "forget_weight")],
                    lw[INKLING2_W.controller_key("v", "gain_weight")],
                    lw[INKLING2_W.attn_norm_weight],
                )
        else:
            h3 = _ref_block_attn_res(
                blocks, partial, lw[INKLING2_W.attn_res_attn_query]
            )
            if msgs is None:
                qh = _ref_rms_norm(h3[0], lw[INKLING2_W.q_input_norm_weight]).to(
                    torch.bfloat16
                )
                kh = _ref_rms_norm(h3[1], lw[INKLING2_W.k_input_norm_weight]).to(
                    torch.bfloat16
                )
                vh = _ref_rms_norm(h3[2], lw[INKLING2_W.v_input_norm_weight]).to(
                    torch.bfloat16
                )
            else:
                qh = _ref_message_gate(
                    h3[0],
                    msgs[0],
                    lw[INKLING2_W.controller_key("attn", "down_weight")],
                    lw[INKLING2_W.controller_key("attn", "forget_weight")],
                    lw[INKLING2_W.controller_key("attn", "gain_weight")],
                    lw[INKLING2_W.q_input_norm_weight],
                )
                kh = _ref_message_gate(
                    h3[1],
                    msgs[1],
                    lw[INKLING2_W.controller_key("k", "down_weight")],
                    lw[INKLING2_W.controller_key("k", "forget_weight")],
                    lw[INKLING2_W.controller_key("k", "gain_weight")],
                    lw[INKLING2_W.k_input_norm_weight],
                )
                vh = _ref_message_gate(
                    h3[2],
                    msgs[2],
                    lw[INKLING2_W.controller_key("v", "down_weight")],
                    lw[INKLING2_W.controller_key("v", "forget_weight")],
                    lw[INKLING2_W.controller_key("v", "gain_weight")],
                    lw[INKLING2_W.v_input_norm_weight],
                )

        # Projections + K/V sconv
        q = F.linear(qh, lw[INKLING2_W.attn_wq_du]).view(T, hq, hd).float()
        k_raw = F.linear(kh, lw[INKLING2_W.attn_wk_dv])
        v_raw = F.linear(vh, lw[INKLING2_W.attn_wv_dv])
        r = F.linear(qh, lw[INKLING2_W.attn_wr_du]).view(T, hq, d_rel).float()
        gate = F.linear(qh, lw[INKLING2_W.attn_gate_attn]).view(T, hq, hd).float()
        sinks = F.linear(qh, lw[INKLING2_W.attn_sink_proj]).float()  # [T, hq]

        if is_loc:
            k_c = (
                _ref_static_sconv(k_raw, lw[INKLING2_W.k_sconv_weight])
                .view(T, hkv, hd)
                .float()
            )
            v_c = (
                _ref_static_sconv(v_raw, lw[INKLING2_W.v_sconv_weight])
                .view(T, hkv, hd)
                .float()
            )
        else:
            k_c = (
                _ref_dynamic_sconv(
                    k_raw,
                    kh,
                    lw[INKLING2_W.k_sconv_static_w],
                    lw[INKLING2_W.k_sconv_weight_proj],
                    hkv,
                )
                .view(T, hkv, hd)
                .float()
            )
            v_c = (
                _ref_dynamic_sconv(
                    v_raw,
                    vh,
                    lw[INKLING2_W.v_sconv_static_w],
                    lw[INKLING2_W.v_sconv_weight_proj],
                    hkv,
                )
                .view(T, hkv, hd)
                .float()
            )

        # L2 clip + V norm + global log scaling
        q = _ref_l2_clip(
            q,
            lw[INKLING2_W.attn_q_l2_clip_scale].float(),
            float(cfg["qk_l2_clip_threshold"]),
        )
        k_c = _ref_l2_clip(k_c, 1.0, float(cfg["qk_l2_clip_threshold"]))
        r = _ref_l2_clip(
            r,
            lw[INKLING2_W.attn_rel_l2_clip_scale].float(),
            float(cfg["rel_l2_clip_threshold"]),
        )
        v_c = v_c * torch.rsqrt(v_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        if not is_loc:
            pos = torch.arange(T, dtype=torch.float32, device=q.device).view(T, 1, 1)
            q = q * (
                1.0
                + float(cfg["log_scaling_alpha"])
                * torch.log1p(pos / float(cfg["log_scaling_n_floor"]))
            )

        # Relative logits & attention
        rel_all = torch.matmul(
            r.reshape(-1, d_rel), lw[INKLING2_W.attn_rel_logits_proj].float()
        ).view(T, hq, rel_ext)
        gqa = hq // hkv
        k_rep = k_c.repeat_interleave(gqa, dim=1)
        v_rep = v_c.repeat_interleave(gqa, dim=1)
        o_heads = []
        sw = int(cfg["sliding_window_size"])
        inv_s = 1.0 / math.sqrt(float(hd))
        for ti in range(T):
            lo = max(0, ti - (sw - 1)) if is_loc else 0
            hi = ti + 1
            scores_h = torch.einsum("hd,shd->hs", q[ti], k_rep[lo:hi]) * inv_s
            dists = ti - torch.arange(lo, hi, device=q.device)
            mask_rel = dists < rel_ext
            if mask_rel.any():
                valid_d = dists[mask_rel]
                bias = rel_all[ti, :, valid_d]  # [hq, n_valid]
                scores_h[:, mask_rel] += bias
            # Include virtual sink logit per head (logsumexp trick matching natural LSE)
            s_max = torch.maximum(scores_h.max(dim=-1).values, sinks[ti])
            exp_scores = torch.exp(scores_h - s_max.unsqueeze(-1))
            exp_sink = torch.exp(sinks[ti] - s_max)
            denom_s = exp_scores.sum(dim=-1) + exp_sink
            probs = exp_scores / denom_s.unsqueeze(-1)
            o_t = torch.einsum("hs,shd->hd", probs, v_rep[lo:hi]) * torch.sigmoid(
                gate[ti]
            )
            o_heads.append(o_t)
        o_gated = torch.stack(o_heads, dim=0).reshape(T, hq * hd).to(torch.bfloat16)
        attn_raw = F.linear(o_gated, lw[INKLING2_W.attn_wo_ud])
        attn_out = _ref_static_sconv(attn_raw, lw[INKLING2_W.attn_sconv_weight])

        if step.is_block_boundary:
            blocks.append(partial)
            partial = attn_out.float()
        else:
            partial = partial + attn_out.float()

        h_mlp = _ref_block_attn_res(blocks, partial, lw[INKLING2_W.attn_res_mlp_query])
        if msgs is None:
            mlp_in = _ref_rms_norm(h_mlp, lw[INKLING2_W.mlp_norm_weight]).to(
                torch.bfloat16
            )
        else:
            mlp_in = _ref_message_gate(
                h_mlp,
                msgs[3],
                lw[INKLING2_W.controller_key("mlp", "down_weight")],
                lw[INKLING2_W.controller_key("mlp", "forget_weight")],
                lw[INKLING2_W.controller_key("mlp", "gain_weight")],
                lw[INKLING2_W.mlp_norm_weight],
            )
        mlp_raw = _ref_inkling2_moe(
            mlp_in,
            lw,
            is_mxfp8=(p in mxfp8_set),
            top_k=int(mc.moe_k),
            route_scale=float(cfg["route_scale"]),
            gate_cap=float(cfg["mlp_gate_softcap"]),
            up_cap=float(cfg["mlp_up_softcap"]),
        )
        mlp_out = _ref_static_sconv(mlp_raw, lw[INKLING2_W.mlp_sconv_weight])
        partial = partial + mlp_out.float()

    final_raw = _ref_block_attn_res(
        blocks, partial, g[INKLING2_W.attn_res_output_query]
    )
    final_hidden = _ref_rms_norm(final_raw, g[W.final_ln_gamma], eps=1e-6).to(
        torch.bfloat16
    )
    logits = F.linear(final_hidden.float(), g[W.lm_head].float())
    cap = float(cfg["final_logit_softcapping"])
    logits = cap * torch.tanh(logits / cap)
    logits[:, int(cfg["unpadded_vocab_size"]) :] = float("-inf")
    return final_hidden, logits, partial_before


def _ref_l2_clip(x: torch.Tensor, scale: Any, thresh: float) -> torch.Tensor:
    eps = 1e-6
    norm = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)
    ratio = norm / thresh
    scale_t = (
        scale
        if torch.is_tensor(scale)
        else torch.tensor(scale, device=x.device, dtype=torch.float32)
    )
    return torch.where(ratio > 1.0, x / ratio, x) * scale_t


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().reshape(-1).float()
    bf = b.detach().reshape(-1).float()
    if af.numel() == 0:
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _build_prefill_inputs(
    token_seqs: List[torch.Tensor],
    block_tables: List[List[int]],
    prefix_lens: Optional[List[int]],
    tags: Tuple[str, ...],
    device: torch.device,
    *,
    mm_features: Optional[List[torch.Tensor]] = None,
    mm_locs: Optional[torch.Tensor] = None,
) -> PyModelInputs:
    flat_ids = torch.cat(token_seqs, dim=0).to(device=device, dtype=torch.int32)
    cu = [0]
    for s in token_seqs:
        cu.append(cu[-1] + int(s.numel()))
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    in_lens_cpu = torch.tensor([int(s.numel()) for s in token_seqs], dtype=torch.int32)
    pref_cpu = torch.tensor(prefix_lens or [0] * len(token_seqs), dtype=torch.int32)
    max_bt = max(len(bt) for bt in block_tables)
    bt_pad = [bt + [0] * (max_bt - len(bt)) for bt in block_tables]
    bt_t = torch.tensor(bt_pad, dtype=torch.int32, device=device)

    attn_dict: Dict[str, PyAttentionInputs] = {}
    for tag in tags:
        ai = PyAttentionInputs()
        ai.is_prefill = True
        ai.is_target_verify = False
        ai.total_tokens = int(flat_ids.numel())
        ai.cu_seqlens_device = cu_t
        ai.input_lengths = in_lens_cpu
        ai.prefix_lengths = pref_cpu
        ai.kv_cache_block_id_device = bt_t
        ai.kv_cache_kernel_block_id_device = bt_t
        attn_dict[tag] = ai

    mi = PyModelInputs()
    mi.input_ids = flat_ids
    mi.attention_inputs = attn_dict
    if mm_features is not None and mm_locs is not None:
        mm = PyMultimodalInputs()
        mm.multimodal_features = mm_features
        mm.mm_features_locs = mm_locs
        mi.multimodal_inputs = mm
    return mi


def _build_decode_inputs(
    token_ids: List[int],
    kv_lens_plus1: List[int],
    block_tables: List[List[int]],
    tags: Tuple[str, ...],
    device: torch.device,
    *,
    is_target_verify: bool = False,
    verify_prefix_lens: Optional[List[int]] = None,
    verify_q_lens: Optional[List[int]] = None,
) -> PyModelInputs:
    flat_ids = torch.tensor(token_ids, dtype=torch.int32, device=device)
    max_bt = max(len(bt) for bt in block_tables)
    bt_pad = [bt + [0] * (max_bt - len(bt)) for bt in block_tables]
    bt_t = torch.tensor(bt_pad, dtype=torch.int32, device=device)
    seq_p1 = torch.tensor(kv_lens_plus1, dtype=torch.int32, device=device)

    attn_dict: Dict[str, PyAttentionInputs] = {}
    for tag in tags:
        ai = PyAttentionInputs()
        ai.is_prefill = False
        ai.is_target_verify = is_target_verify
        ai.total_tokens = int(flat_ids.numel())
        ai.kv_cache_block_id_device = bt_t
        ai.kv_cache_kernel_block_id_device = bt_t
        if is_target_verify:
            assert verify_prefix_lens is not None and verify_q_lens is not None
            ai.prefix_lengths = torch.tensor(verify_prefix_lens, dtype=torch.int32)
            ai.input_lengths = torch.tensor(verify_q_lens, dtype=torch.int32)
        else:
            ai.sequence_lengths_plus_1_device = seq_p1
        attn_dict[tag] = ai

    mi = PyModelInputs()
    mi.input_ids = flat_ids
    mi.attention_inputs = attn_dict
    return mi


class TestInkling2DeviceMetadataFlags(unittest.TestCase):
    def test_models_and_graph_owner_advertise_device_only_flags(self) -> None:
        m = Inkling2Model.__new__(Inkling2Model)
        mtp = Inkling2MtpModel.__new__(Inkling2MtpModel)
        self.assertTrue(m.supports_device_only_attention_metadata)
        self.assertTrue(mtp.supports_device_only_attention_metadata)
        owner = Inkling2GraphOwner(("full_kv", "sconv_state"))
        self.assertTrue(Inkling2GraphOwner.cuda_graph_uses_device_metadata)
        self.assertTrue(Inkling2GraphOwner.skip_host_block_table_mirror_d2h)
        self.assertTrue(owner.cuda_graph_uses_device_metadata)
        self.assertTrue(owner.skip_host_block_table_mirror_d2h)


@unittest.skipUnless(
    torch.cuda.is_available(), "Inkling2Model tests require CUDA B300/Blackwell"
)
class TestInkling2Model(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)

    def _init_model_and_cache(
        self,
        *,
        is_loop: bool,
        num_physical_layers: int,
        mxfp8_layers: Optional[List[int]] = None,
        capture_aux_layer_ids: Optional[List[int]] = None,
        num_blocks: int = 32,
        seed: int = 42,
        state_tail_pad: int = 0,
    ) -> Tuple[
        Inkling2Model, ModelConfig, Dict[str, Any], ModelWeights, _MockTaggedKVCache
    ]:
        mc, pc, cfg = _make_inkling2_test_config(
            is_loop=is_loop,
            num_physical_layers=num_physical_layers,
            mxfp8_layers=mxfp8_layers,
            capture_aux_layer_ids=capture_aux_layer_ids,
        )
        mw = _build_synthetic_weights(mc, pc, cfg, self.device, seed=seed)
        model = Inkling2Model(mc, pc, mw, max_generate_batch_size=16)

        sched = get_inkling2_logical_schedule(mc)
        cache = _MockTaggedKVCache(
            num_logical_layers=int(cfg["num_logical_layers"]),
            local_kv_heads=int(mc.attn_config.kv_head_num),
            head_dim=int(mc.attn_config.size_per_head),
            hidden_size=int(mc.hidden_size),
            num_blocks=num_blocks,
            block_size=int(mc.attn_config.tokens_per_block),
            device=self.device,
            local_layer_ids=set(int(i) for i in cfg["local_layer_ids"]),
            physical_idx_by_logical=[s.physical_idx for s in sched],
            state_tail_pad=state_tail_pad,
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=cache)))
        return model, mc, cfg, mw, cache

    def test_linear_small_style_prefill_and_decode_parity(self) -> None:
        # 12P->12L Small-style linear model with mixed NVFP4 (0..5) and MXFP8 (6..11) layers
        model, mc, cfg, mw, _ = self._init_model_and_cache(
            is_loop=False,
            num_physical_layers=12,
            mxfp8_layers=[6, 7, 8, 9, 10, 11],
            state_tail_pad=16,
        )
        tags = model._expected_cache_tags
        seq0 = torch.tensor([11, 22, 33, 44, 55], dtype=torch.int32, device=self.device)
        seq1 = torch.tensor(
            [101, 102, 103, 104, 105, 106, 107], dtype=torch.int32, device=self.device
        )

        # Warmup without kv_cache check
        saved_cache = model.kv_cache
        model.kv_cache = None
        w_out = model(_build_prefill_inputs([seq0], [[1]], [0], tags, self.device))
        self.assertEqual(tuple(w_out.hidden_states.shape), (5, mc.hidden_size))
        model.kv_cache = saved_cache

        # Batched prefill (Blackwell NVFP4+MXFP8 kernels vs W4A32 oracle + exact reference backend)
        pref_mi = _build_prefill_inputs(
            [seq0, seq1], [[1, 2], [3, 4]], [0, 0], tags, self.device
        )
        pref_out = model(pref_mi).hidden_states
        model.forward_post_layers(pref_out)

        ref_h0, ref_l0, _ = _ref_single_seq_forward(seq0, mc, cfg, mw)
        ref_h1, ref_l1, _ = _ref_single_seq_forward(seq1, mc, cfg, mw)
        # Random IID W4A4 activations over 12 layers accumulate ~2.5% quantization noise vs FP32 ref.
        self.assertGreater(_cos_sim(pref_out[:5], ref_h0), 0.95)
        self.assertGreater(_cos_sim(pref_out[5:], ref_h1), 0.95)

        # Verify exact wiring parity (>0.999) when MoE runs in matched FP32-activation mode
        saved_backends = [l.mlp._backend for l in model.layers]
        for l in model.layers:
            l.mlp._backend = "reference"
        pref_ref_out = model(pref_mi).hidden_states
        pref_ref_logits = model.forward_post_layers(pref_ref_out)
        self.assertGreater(_cos_sim(pref_ref_out[:5], ref_h0), 0.999)
        self.assertGreater(_cos_sim(pref_ref_out[5:], ref_h1), 0.999)
        self.assertGreater(
            _cos_sim(
                pref_ref_logits[4, : cfg["unpadded_vocab_size"]],
                ref_l0[4, : cfg["unpadded_vocab_size"]],
            ),
            0.999,
        )
        self.assertGreater(
            _cos_sim(
                pref_ref_logits[11, : cfg["unpadded_vocab_size"]],
                ref_l1[6, : cfg["unpadded_vocab_size"]],
            ),
            0.999,
        )

        # Step-by-step decode continuation (3 steps per request, reference backend for exact top-1 + cos)
        cur_0 = seq0
        cur_1 = seq1
        dec_logits = pref_ref_logits
        for step_i in range(3):
            tok0 = int(
                torch.argmax(
                    pref_ref_logits[4] if step_i == 0 else dec_logits[0]
                ).item()
            )
            tok1 = int(
                torch.argmax(
                    pref_ref_logits[11] if step_i == 0 else dec_logits[1]
                ).item()
            )
            dec_mi = _build_decode_inputs(
                [tok0, tok1],
                [len(cur_0) + 1, len(cur_1) + 1],
                [[1, 2], [3, 4]],
                tags,
                self.device,
            )
            dec_h = model(dec_mi).hidden_states
            dec_logits = model.forward_post_layers(dec_h)
            cur_0 = torch.cat(
                [cur_0, torch.tensor([tok0], dtype=torch.int32, device=self.device)]
            )
            cur_1 = torch.cat(
                [cur_1, torch.tensor([tok1], dtype=torch.int32, device=self.device)]
            )
            r_h0, r_l0, _ = _ref_single_seq_forward(cur_0, mc, cfg, mw)
            r_h1, r_l1, _ = _ref_single_seq_forward(cur_1, mc, cfg, mw)
            self.assertGreater(_cos_sim(dec_h[0], r_h0[-1]), 0.999)
            self.assertGreater(_cos_sim(dec_h[1], r_h1[-1]), 0.999)
            self.assertEqual(
                int(torch.argmax(dec_logits[0]).item()),
                int(torch.argmax(r_l0[-1]).item()),
            )
            self.assertEqual(
                int(torch.argmax(dec_logits[1]).item()),
                int(torch.argmax(r_l1[-1]).item()),
            )
        for l, b in zip(model.layers, saved_backends):
            l.mlp._backend = b

    def test_loop_prefill_chunked_prefix_verify_decode_parity(self) -> None:
        # 18P -> 30L 3-pass Inkling2Loop
        model, mc, cfg, mw, cache = self._init_model_and_cache(
            is_loop=True, num_physical_layers=18, num_blocks=48, seed=7
        )
        tags = model._expected_cache_tags

        # 20 tokens -> crosses block boundary at block_size=16 (blocks [1, 2])!
        full_seq = torch.arange(10, 30, dtype=torch.int32, device=self.device)
        ref_h, ref_l, _ = _ref_single_seq_forward(full_seq, mc, cfg, mw)

        # 1. Single full prefill (Blackwell kernels for chunk/prefix/verify self-consistency,
        #    plus reference-backend exact parity check against PyTorch oracle)
        h_full = model(
            _build_prefill_inputs([full_seq], [[1, 2]], [0], tags, self.device)
        ).hidden_states
        l_full = model.forward_post_layers(h_full)
        # 30 layers of synthetic IID 4-bit activation quantization vs FP32 oracle
        self.assertGreater(_cos_sim(h_full, ref_h), 0.85)
        self.assertGreater(
            _cos_sim(
                l_full[:, : cfg["unpadded_vocab_size"]],
                ref_l[:, : cfg["unpadded_vocab_size"]],
            ),
            0.85,
        )

        # 2. Chunked prefill: chunk1 = 12 tokens (prefix=0), chunk2 = 8 tokens (prefix=12)
        cache_chunk = _MockTaggedKVCache(
            num_logical_layers=int(cfg["num_logical_layers"]),
            local_kv_heads=int(mc.attn_config.kv_head_num),
            head_dim=int(mc.attn_config.size_per_head),
            hidden_size=int(mc.hidden_size),
            num_blocks=48,
            block_size=int(mc.attn_config.tokens_per_block),
            device=self.device,
            local_layer_ids=set(int(i) for i in cfg["local_layer_ids"]),
            physical_idx_by_logical=[
                s.physical_idx for s in get_inkling2_logical_schedule(mc)
            ],
        )
        model.initialize(SimpleNamespace(kv_cache=cache_chunk))

        h_c1 = model(
            _build_prefill_inputs([full_seq[:12]], [[5, 6]], [0], tags, self.device)
        ).hidden_states
        h_c2 = model(
            _build_prefill_inputs([full_seq[12:]], [[5, 6]], [12], tags, self.device)
        ).hidden_states
        h_chunked = torch.cat([h_c1, h_c2], dim=0)
        self.assertGreater(_cos_sim(h_chunked, h_full), 0.9999)
        self.assertLess((h_chunked - h_full).abs().max().item(), 0.25)

        # 3. Prefix cache hit: reuse block 5 (tokens 0..15!) from chunked prefill into a new suffix of 4 tokens
        #    (allocating block 7 for suffix 16..19 -> block_table [5, 7], prefix_len=16)
        h_hit = model(
            _build_prefill_inputs([full_seq[16:]], [[5, 7]], [16], tags, self.device)
        ).hidden_states
        self.assertGreater(_cos_sim(h_hit, h_full[16:]), 0.9999)
        self.assertLess((h_hit - h_full[16:]).abs().max().item(), 0.25)

        # 4. Multi-token Target Verify (3 speculative tokens on prefix of 20 tokens -> total 23)
        #    Compare Blackwell target verify vs eager full prefill including verify tokens!
        verify_toks = [41, 42, 43]
        dec_ver_h = model(
            _build_decode_inputs(
                verify_toks,
                [],
                [[5, 7]],
                tags,
                self.device,
                is_target_verify=True,
                verify_prefix_lens=[20],
                verify_q_lens=[3],
            )
        ).hidden_states
        ver_seq = torch.cat(
            [full_seq, torch.tensor(verify_toks, dtype=torch.int32, device=self.device)]
        )
        cache_ver_full = _MockTaggedKVCache(
            num_logical_layers=int(cfg["num_logical_layers"]),
            local_kv_heads=int(mc.attn_config.kv_head_num),
            head_dim=int(mc.attn_config.size_per_head),
            hidden_size=int(mc.hidden_size),
            num_blocks=48,
            block_size=int(mc.attn_config.tokens_per_block),
            device=self.device,
            local_layer_ids=set(int(i) for i in cfg["local_layer_ids"]),
            physical_idx_by_logical=[
                s.physical_idx for s in get_inkling2_logical_schedule(mc)
            ],
        )
        model.initialize(SimpleNamespace(kv_cache=cache_ver_full))
        h_ver_full = model(
            _build_prefill_inputs([ver_seq], [[8, 9]], [0], tags, self.device)
        ).hidden_states
        self.assertGreater(_cos_sim(dec_ver_h, h_ver_full[-3:]), 0.97)

        # 5. Reference-MoE check against PyTorch oracle across all 30 loop layers (including verify)
        for l in model.layers:
            l.mlp._backend = "reference"
        cache_ref_ver = _MockTaggedKVCache(
            num_logical_layers=int(cfg["num_logical_layers"]),
            local_kv_heads=int(mc.attn_config.kv_head_num),
            head_dim=int(mc.attn_config.size_per_head),
            hidden_size=int(mc.hidden_size),
            num_blocks=48,
            block_size=int(mc.attn_config.tokens_per_block),
            device=self.device,
            local_layer_ids=set(int(i) for i in cfg["local_layer_ids"]),
            physical_idx_by_logical=[
                s.physical_idx for s in get_inkling2_logical_schedule(mc)
            ],
        )
        model.initialize(SimpleNamespace(kv_cache=cache_ref_ver))
        _ = model(_build_prefill_inputs([full_seq], [[1, 2]], [0], tags, self.device))
        h_ref_ver = model(
            _build_decode_inputs(
                verify_toks,
                [],
                [[1, 2]],
                tags,
                self.device,
                is_target_verify=True,
                verify_prefix_lens=[20],
                verify_q_lens=[3],
            )
        ).hidden_states
        model.initialize(SimpleNamespace(kv_cache=cache_ver_full))
        h_ref_full23 = model(
            _build_prefill_inputs([ver_seq], [[3, 4]], [0], tags, self.device)
        ).hidden_states
        l_ref_20 = model.forward_post_layers(h_ref_full23[:20])
        self.assertGreater(_cos_sim(h_ref_ver, h_ref_full23[-3:]), 0.999)
        self.assertGreater(_cos_sim(h_ref_full23[:20], ref_h), 0.999)
        self.assertGreater(
            _cos_sim(
                l_ref_20[:, : cfg["unpadded_vocab_size"]],
                ref_l[:, : cfg["unpadded_vocab_size"]],
            ),
            0.999,
        )
        # Verify logits cos > 0.999 and top-1 prediction agreement where logit margin > 0.1
        top2 = torch.topk(ref_l[:, : cfg["unpadded_vocab_size"]], 2, dim=-1).values
        confident = (top2[:, 0] - top2[:, 1]) > 0.1
        if confident.any():
            self.assertTrue(
                torch.equal(
                    torch.argmax(l_ref_20, dim=-1)[confident],
                    torch.argmax(ref_l, dim=-1)[confident],
                )
            )

    def test_multimodal_scatter_strictly_post_embed_norm(self) -> None:
        model, mc, cfg, mw, _ = self._init_model_and_cache(
            is_loop=True, num_physical_layers=18, num_blocks=16, seed=11
        )
        tags = model._expected_cache_tags
        # Set large non-unit embed_norm weight so applying norm AFTER vs BEFORE is huge
        model.embed_norm.weight.data.fill_(2.5)
        mw.global_weights[INKLING2_W.embed_norm_weight].fill_(2.5)

        ids = torch.tensor(
            [5, 200054 % mc.vocab_size, 200054 % mc.vocab_size, 7],
            dtype=torch.int32,
            device=self.device,
        )
        mm_feat = (
            torch.randn(2, mc.hidden_size, dtype=torch.bfloat16, device=self.device)
            * 4.0
        ) + 3.0
        captured: Dict[str, torch.Tensor] = {}
        model._checkpoint_hook = lambda name, t: captured.setdefault(name, t.clone())

        mi = _build_prefill_inputs(
            [ids],
            [[1]],
            [0],
            tags,
            self.device,
            mm_features=[mm_feat],
            mm_locs=torch.tensor([1], dtype=torch.int32, device=self.device),
        )
        out_h = model(mi).hidden_states
        post_emb = captured["post_embed_norm"]
        # Image slots must match raw mm_feat verbatim (NOT scaled/normalized by embed_norm!)
        self.assertTrue(torch.equal(post_emb[1:3], mm_feat))

        ref_h, _, _ = _ref_single_seq_forward(
            ids, mc, cfg, mw, mm_override=([mm_feat], [1])
        )
        self.assertGreater(_cos_sim(out_h, ref_h), 0.85)
        for l in model.layers:
            l.mlp._backend = "reference"
        out_ref_h = model(mi).hidden_states
        self.assertGreater(_cos_sim(out_ref_h, ref_h), 0.999)

    def test_aux_hidden_capture_and_forward_post_layers_tp1_tp8(self) -> None:
        aux_ids = [2, 5, 11, 30]
        model, mc, cfg, mw, _ = self._init_model_and_cache(
            is_loop=True,
            num_physical_layers=18,
            capture_aux_layer_ids=aux_ids,
            num_blocks=16,
            seed=19,
        )
        for l in model.layers:
            l.mlp._backend = "reference"
        tags = model._expected_cache_tags
        seq = torch.tensor([3, 8, 12, 25], dtype=torch.int32, device=self.device)
        out = model(_build_prefill_inputs([seq], [[1]], [0], tags, self.device))
        self.assertIsNotNone(out.mtp_target_hidden_states)
        self.assertEqual(
            tuple(out.mtp_target_hidden_states.shape),
            (4, len(aux_ids) * mc.hidden_size),
        )

        ref_final, _, partial_before = _ref_single_seq_forward(seq, mc, cfg, mw)
        for idx, lid in enumerate(aux_ids):
            chunk = out.mtp_target_hidden_states[
                :, idx * mc.hidden_size : (idx + 1) * mc.hidden_size
            ]
            expected = (
                ref_final if lid == cfg["num_logical_layers"] else partial_before[lid]
            )
            self.assertGreater(_cos_sim(chunk, expected), 0.999)

        # forward_post_layers softcap/masking TP=1 and TP=8 check with unpadded=200058, vocab=201024
        full_vocab = 201024
        unpadded_vocab = 200058
        raw_logits = torch.linspace(
            -60.0, 60.0, 2 * full_vocab, device=self.device, dtype=torch.float32
        ).view(2, full_vocab)
        saved_unpadded = model.unpadded_vocab_size
        saved_tp_rank = model.parallelism_config.tp_rank
        try:
            model.unpadded_vocab_size = unpadded_vocab
            model.parallelism_config.tp_rank = 0
            p1 = model._apply_logit_softcap_and_vocab_mask(raw_logits)
            self.assertTrue(torch.isfinite(p1[:, :unpadded_vocab]).all())
            self.assertTrue(torch.isneginf(p1[:, unpadded_vocab:]).all())
            expected_cap = 30.0 * torch.tanh(raw_logits[:, :unpadded_vocab] / 30.0)
            self.assertLess(
                (p1[:, :unpadded_vocab] - expected_cap).abs().max().item(), 1e-5
            )

            local_v = full_vocab // 8  # 25128
            gathered = []
            for r in range(8):
                model.parallelism_config.tp_rank = r
                shard = raw_logits[:, r * local_v : (r + 1) * local_v]
                out_r = model._apply_logit_softcap_and_vocab_mask(shard)
                self.assertEqual(out_r.dtype, torch.float32)
                self.assertTrue(out_r.is_contiguous())
                gathered.append(out_r)
            p8 = torch.cat(gathered, dim=-1)
            self.assertTrue(torch.equal(p8, p1))
        finally:
            model.unpadded_vocab_size = saved_unpadded
            model.parallelism_config.tp_rank = saved_tp_rank

    def _run_cuda_graph_decode_suite(self, is_loop: bool) -> None:
        n_phys = 18 if is_loop else 12
        model, mc, _, mw, cache = self._init_model_and_cache(
            is_loop=is_loop,
            num_physical_layers=n_phys,
            num_blocks=64,
            seed=23 if is_loop else 29,
        )
        tags = model._expected_cache_tags
        self.assertIsNone(
            model.prepare_fmha_impl(
                _build_decode_inputs([1], [1], [[1]], tags, self.device),
                is_cuda_graph=False,
            )
        )
        owner = model.prepare_fmha_impl(
            _build_decode_inputs([1], [1], [[1]], tags, self.device), is_cuda_graph=True
        )
        self.assertIsInstance(owner, Inkling2GraphOwner)
        self.assertTrue(model.supports_device_only_attention_metadata)
        self.assertTrue(owner.cuda_graph_uses_device_metadata)
        self.assertTrue(owner.skip_host_block_table_mirror_d2h)
        seqs = [
            torch.tensor([2, 3, 4, 5, 6], dtype=torch.int32, device=self.device),
            torch.tensor([10, 11, 12], dtype=torch.int32, device=self.device),
            torch.tensor([20, 21, 22, 23], dtype=torch.int32, device=self.device),
        ]
        model(
            _build_prefill_inputs(seqs, [[1], [2], [3]], [0, 0, 0], tags, self.device)
        )

        # Static graph capture buffers for fixed graph_bs=4
        graph_bs = 4
        max_bt_cols = 4
        static_ids = torch.zeros(graph_bs, dtype=torch.int32, device=self.device)
        static_bt = torch.zeros(
            (graph_bs, max_bt_cols), dtype=torch.int32, device=self.device
        )
        static_seq_p1 = torch.ones(graph_bs, dtype=torch.int32, device=self.device)

        static_attn = {}
        for t in tags:
            ai = PyAttentionInputs()
            ai.is_prefill = False
            ai.is_target_verify = False
            ai.is_cuda_graph = True
            ai.total_tokens = graph_bs
            ai.kv_cache_block_id_device = static_bt
            ai.kv_cache_kernel_block_id_device = static_bt
            ai.sequence_lengths_plus_1_device = static_seq_p1
            static_attn[t] = ai
        static_mi = PyModelInputs()
        static_mi.input_ids = static_ids
        static_mi.attention_inputs = static_attn

        # Eager warmup once at capture shape (snapshot cache before capture/warmup mutations)
        base_snap = cache.clone_buffers()
        static_ids.copy_(
            torch.tensor([7, 13, 0, 0], dtype=torch.int32, device=self.device)
        )
        static_seq_p1.copy_(
            torch.tensor([6, 4, 1, 1], dtype=torch.int32, device=self.device)
        )
        static_bt.copy_(
            torch.tensor(
                [[1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                dtype=torch.int32,
                device=self.device,
            )
        )
        owner.prepare_cuda_graph(static_attn)
        _ = model(static_mi, fmha_impl=owner)
        cache.restore_buffers(base_snap)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = model(static_mi, fmha_impl=owner)
        torch.cuda.synchronize()
        cache.restore_buffers(base_snap)

        # 10 replays changing live request subset, token IDs, seq lens, and block tables
        eager_snap = cache.clone_buffers()
        graph_snap = cache.clone_buffers()
        for r_idx in range(10):
            if r_idx % 3 == 0:
                live_bs = 2
                toks = [30 + r_idx, 40 + r_idx, 0, 0]
                lens = [6 + r_idx // 3, 4 + r_idx // 3, 1, 1]
                bts = [[1, 4, 0, 0], [2, 5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
            elif r_idx % 3 == 1:
                live_bs = 3
                toks = [50 + r_idx, 60 + r_idx, 70 + r_idx, 0]
                lens = [7 + r_idx // 3, 5 + r_idx // 3, 5 + r_idx // 3, 1]
                bts = [[1, 4, 0, 0], [2, 5, 0, 0], [3, 6, 0, 0], [0, 0, 0, 0]]
            else:
                live_bs = 1
                toks = [80 + r_idx, 0, 0, 0]
                lens = [8 + r_idx // 3, 1, 1, 1]
                bts = [[1, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

            static_ids.copy_(torch.tensor(toks, dtype=torch.int32, device=self.device))
            static_seq_p1.copy_(
                torch.tensor(lens, dtype=torch.int32, device=self.device)
            )
            static_bt.copy_(torch.tensor(bts, dtype=torch.int32, device=self.device))

            # Eager step from eager_snap
            cache.restore_buffers(eager_snap)
            eager_mi = _build_decode_inputs(toks, lens, bts, tags, self.device)
            eager_h = model(eager_mi).hidden_states[:live_bs].clone()
            eager_snap = cache.clone_buffers()

            # Graph replay from graph_snap
            cache.restore_buffers(graph_snap)
            owner.prepare_cuda_graph(static_attn)
            graph.replay()
            torch.cuda.synchronize()
            g_h = graph_out.hidden_states[:live_bs].clone()
            graph_snap = cache.clone_buffers()

            self.assertEqual(
                (eager_h - g_h).abs().max().item(),
                0.0,
                f"CUDA Graph replay {r_idx} (is_loop={is_loop}, live_bs={live_bs}) diverged from eager!",
            )

        with self.assertRaises(RuntimeError):
            owner.prepare_cuda_graph({"wrong_tag": static_attn[tags[0]]})

    def test_cuda_graph_capture_and_10_replays_linear_and_loop(self) -> None:
        self._run_cuda_graph_decode_suite(is_loop=False)
        self._run_cuda_graph_decode_suite(is_loop=True)

    def test_small_sharding_structure_tp8_ep8(self) -> None:
        # Validate Small-style (48P->48L, mixed NVFP4 0..39 + MXFP8 40..47, 128 experts, vocab=201024/unpadded=200058)
        # construction and rank-local geometry at TP=8, EP=8 on single GPU.
        local_ids = [i for i in range(48) if (i % 6) != 5]
        mxfp8_ids = list(range(40, 48))
        for rank in (0, 7):
            mc, pc, cfg = _make_inkling2_test_config(
                is_loop=False,
                hidden_size=512,
                intermediate_size=128,
                num_heads=32,
                num_kv_heads=8,
                head_dim=128,
                n_routed_experts=128,
                vocab_size=201024,
                unpadded_vocab_size=200058,
                num_physical_layers=48,
                local_layer_ids=local_ids,
                mxfp8_layers=mxfp8_ids,
                tp_size=8,
                tp_rank=rank,
                ep_size=8,
                ep_rank=rank,
            )
            mw = _build_synthetic_weights(mc, pc, cfg, self.device, seed=100 + rank)
            model = Inkling2Model(mc, pc, mw, max_generate_batch_size=32)

            self.assertEqual(len(model.layers), 48)
            self.assertEqual(model.layers[0].self_attn.num_heads, 4)
            self.assertEqual(model.layers[0].self_attn.num_kv_heads, 1)
            self.assertEqual(model.layers[0].mlp.num_local_experts, 16)
            self.assertEqual(model.layers[0].mlp.scheme, "nvfp4")
            self.assertEqual(model.layers[40].mlp.scheme, "mxfp8")
            self.assertEqual(model.layers[5].self_attn.is_local, False)
            self.assertEqual(
                model._expected_cache_tags, (SWA_KV_TAG, FULL_KV_TAG, SCONV_STATE_TAG)
            )

            # Verify rank-local softcap/masking cutoff on rank 0 vs rank 7
            local_v = 201024 // 8  # 25128
            dummy_logits = torch.ones(
                (1, local_v), dtype=torch.float32, device=self.device
            )
            masked = model._apply_logit_softcap_and_vocab_mask(dummy_logits)
            if rank == 0:
                self.assertTrue(torch.isfinite(masked).all())
            else:
                cutoff = 200058 - 7 * local_v  # 24162
                self.assertTrue(torch.isfinite(masked[:, :cutoff]).all())
                self.assertTrue(torch.isneginf(masked[:, cutoff:]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
